"""Stage 5 tests (predict.py + monitor.py). Uses a THROWAWAY MLflow database and prediction folder in a temp
folder - the real registry and work/predictions are not touched.  Run: python -m monitoring.test_monitor"""
import os
import shutil
import tempfile
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient

from promotion import gate
from promotion import golden
from monitoring import monitor
from inference import predict
from ingestion.data_gen import make_sales
from training.train_tracked import track_run

HERE = Path(__file__).resolve().parents[1]
sales = pd.read_csv(os.environ.get("MLOPS_TEST_SALES", HERE / "work" / "sales.csv"))
ok_count = 0


def check(name, cond, extra=""):
    global ok_count
    print(("PASS " if cond else "FAIL "), name, extra)
    assert cond, name
    ok_count += 1


def refused(fn, *words):
    try:
        fn()
    except SystemExit as e:
        return all(w in str(e) for w in words)
    return False


# ---- retrain rules (pure) ----
def wk(week, wmape=18.0, bias=0.0, base=30.0):
    return {"week": week, "wmape": wmape, "bias": bias, "baseline_wmape": base}

REF = 18.0
check("rules: one scored week is not enough to decide", monitor.decide([wk(1, 40.0)], REF)[0] == "ok")
check("rules: healthy weeks -> ok", monitor.decide([wk(1), wk(2), wk(3)], REF)[0] == "ok")
check("rules: ONE bad week does not trigger", monitor.decide([wk(1), wk(2), wk(3, wmape=25.0)], REF)[0] == "ok")
a = monitor.decide([wk(1), wk(2, wmape=25.0), wk(3, wmape=25.0)], REF)
check("rules: two bad weeks in a row -> retrain (accuracy)", a[0] == "retrain" and "accuracy" in a[1][0], a[1][0][:40])
check("rules: bad week then good week resets", monitor.decide([wk(1, wmape=25.0), wk(2, wmape=25.0), wk(3)], REF)[0] == "ok")
check("rules: just inside the margin is fine", monitor.decide([wk(1, wmape=20.5), wk(2, wmape=20.5)], REF)[0] == "ok")
b = monitor.decide([wk(1, bias=7.0), wk(2, bias=7.0)], REF)
check("rules: persistent over-forecast bias -> retrain", b[0] == "retrain" and "bias" in b[1][0])
b = monitor.decide([wk(1, bias=-7.0), wk(2, bias=-7.0)], REF)
check("rules: persistent under-forecast bias -> retrain", b[0] == "retrain" and "bias" in b[1][0])
check("rules: bias that flips sign (a holiday spike: under, then over) -> ok", monitor.decide([wk(1, bias=-7.0), wk(2, bias=7.0)], REF)[0] == "ok")
c = monitor.decide([wk(1, wmape=19, base=18), wk(2, wmape=19, base=18)], REF)
check("rules: not better than 'same as last week' -> retrain", c[0] == "retrain" and "baseline" in c[1][0])
check("rules: weeks given out of order are sorted", monitor.decide([wk(3, wmape=25.0), wk(1), wk(2, wmape=25.0)], REF)[0] == "retrain")

# ---- predict / monitor on a throwaway registry ----
tmp = Path(tempfile.mkdtemp())
try:
    os.chdir(tmp)                                    # MLflow writes artifacts to ./mlruns -> keep them in the temp folder
    uri = f"sqlite:///{tmp / 'test.db'}"
    predict.PRED_DIR = monitor.PRED_DIR = tmp / "predictions"

    check("predict: refuses when there is no champion", refused(lambda: predict.load_champion(uri), "no champion"))
    track_run(sales, "test", tracking_uri=uri)
    gold = golden.load_golden(training_sales=sales)
    gate.run_gate(uri, gold, tmp / "reports", meta=golden.golden_meta("v1"))        # promotes v1, writes gate_golden_wmape
    model, version = predict.load_champion(uri)
    check("predict: loads the champion", str(version) == "1")

    week = 121
    truth = make_sales(week, week, noise_seed=7)                                   # stands in for "what really happens"
    plan = truth[predict.PLAN_COLS]                                                # only promo/price are known in advance
    fc = predict.make_forecast(model, sales, plan, week)
    check("predict: one forecast per planned store-product", len(fc) == 600 and fc.pred.notna().all())
    check("predict: forecasts are not negative", (fc.pred >= 0).all())
    check("predict: refuses a week that is not right after the history", refused(lambda: predict.make_forecast(model, sales, plan, 122), "right after"))
    new_store = plan.copy()
    new_store.iloc[0, new_store.columns.get_loc("store_id")] = 99                  # one row for a store never seen before
    check("predict: refuses a store-product with no history", refused(lambda: predict.make_forecast(model, sales, new_store, week), "no history"))
    check("predict: refuses duplicate plan rows", refused(lambda: predict.make_forecast(model, sales, pd.concat([plan, plan.head(1)]), week), "duplicate"))
    gappy = sales[~((sales.week == 60) & (sales.store_id == 1))]
    check("predict: refuses history with gaps", refused(lambda: predict.make_forecast(model, gappy, plan, week), "not clean"))
    check("predict: refuses a plan with missing columns", refused(lambda: predict.make_forecast(model, sales, plan.drop(columns="price"), week), "missing columns"))
    short = sales[sales.week > 80]                                                  # only 40 weeks of history -> no lag_52
    check("predict: refuses when lag_52 cannot be built", refused(lambda: predict.make_forecast(model, short, plan, week), "52 weeks"))

    path = predict.save_forecast(fc, version, week)
    check("predict: forecast saved with the model version", pd.read_csv(path).model_version.eq(1).all())
    check("predict: a saved forecast is never overwritten", refused(lambda: predict.save_forecast(fc, version, week), "never overwritten"))

    # week 121 happens: actuals arrive
    sales2 = pd.concat([sales, truth], ignore_index=True)
    check("monitor: refuses to score before actuals exist", refused(lambda: monitor.score_week(pd.read_csv(path), sales, week), "missing"))
    s = monitor.score_week(pd.read_csv(path), sales2, week)
    check("monitor: scores the week (sane WMAPE, better than last-week baseline)",
          5 < s["wmape"] < 40 and s["wmape"] < s["baseline_wmape"], f"WMAPE {s['wmape']:.1f}% vs baseline {s['baseline_wmape']:.1f}%")
    check("monitor: logged the first time", monitor.log_week(s, version, uri) is True)
    check("monitor: not logged twice for the same week and model", monitor.log_week(s, version, uri) is False)
    got = monitor.scored_weeks(version, uri)
    check("monitor: reads the logged weeks back", len(got) == 1 and got[0]["week"] == 121 and abs(got[0]["wmape"] - s["wmape"]) < 1e-9)
    ref = monitor.reference_wmape(version, uri, None)
    check("monitor: reference comes from the model's gate tag", abs(ref - 18.24) < 0.01, f"{ref}")
    check("monitor: one week is not enough to decide", monitor.decide(got, ref)[0] == "ok")
    check("monitor: another model version has its own history", monitor.scored_weeks("2", uri) == [])

    # ---- input-drift PSI logged next to the accuracy, one run per model version, one step per week ----
    psi = monitor.drift_for_week(sales2, week)
    check("drift: weekly numbers for the scored week = covariate + prior + concept PSI, normal data is stable",
          set(psi) == set(tuple(monitor.PSI_KEYS) + tuple(monitor.CONCEPT_KEYS) + (monitor.DEPTH_KEY,)) and all(v < 0.1 for v in psi.values()), str({k: round(v, 3) for k, v in psi.items()}))
    check("drift: concept PSI is skipped (marginal ones kept) when the window has no full year before it",
          set(monitor.drift_for_week(sales2[sales2.week > 68], 121)) == set(monitor.PSI_KEYS))  # no concept, no depth
    check("drift: no PSI when there is not a full year of history before the week", monitor.drift_for_week(sales2[sales2.week > 80], week) == {})
    s2 = {"week": 122, "wmape": 17.5, "bias": 0.4, "baseline_wmape": 30.0, "by_store": {1: 17.0}}
    check("monitoring: a week already logged is never rewritten (even if PSI is offered later)",
          monitor.log_week({**s, "week": 121}, version, uri, psi) is False)
    check("drift: a new week is logged with its PSI", monitor.log_week(s2, version, uri, {"psi_price_ratio": 0.02, "psi_promo_flag": 0.0, "psi_rel_units": 0.6}) is True)
    check("drift: logging the same week again is ignored", monitor.log_week(s2, version, uri, {"psi_rel_units": 9.9}) is False)
    mlflow.set_tracking_uri(uri)
    c_ = MlflowClient()
    runs = c_.search_runs([c_.get_experiment_by_name(monitor.EXPERIMENT).experiment_id])
    check("monitoring: ONE run per model version (weeks are steps)", len(runs) == 1 and runs[0].data.tags["model_version"] == "1")
    check("monitoring: the accuracy history has one step per week", [x["week"] for x in monitor.scored_weeks(version, uri)] == [121, 122])

    # ---- Pushgateway metrics (built in memory; nothing is sent) ----
    from monitoring import metrics_push
    from prometheus_client import generate_latest
    flags = [{"type": "prior", "level": "DRIFT"}]
    txt = generate_latest(metrics_push.build_registry("1", {**s, "week": 121}, 18.24, "retrain", psi, flags)).decode()
    check("pushgateway: accuracy, retrain flag, PSI per signal and drift level are all built",
          all(k in txt for k in ("forecast_wmape_percent", "forecast_retrain_recommended{model_version=\"1\"} 1.0", "drift_psi{", "signal=\"rel_units\"",
                                 "drift_level{model_version=\"1\",type=\"prior\"} 2.0")))
    check("pushgateway: switched off (no URL) = nothing happens", metrics_push.push("1", s, 18.24, "ok", psi, None, url=None) is False)
    check("pushgateway: a dead gateway never breaks the run", metrics_push.push("1", s, 18.24, "ok", psi, None, url="http://127.0.0.1:1") is False)
    dw = monitor.drift_weeks(version, uri)
    check("drift: PSI read back per week with its status",
          [w["week"] for w in dw] == [122] and dw[0]["rel_units"]["status"] == "DRIFT" and dw[0]["price_ratio"]["status"] == "stable")
    two_bad = dw + [{"week": 123, "rel_units": {"psi": 0.7, "status": "DRIFT"}}]
    a_ = monitor.drift.assess(two_bad)
    check("drift: two weeks of drift in a row -> early warning with the start week",
          a_["rel_units"]["level"] == "DRIFT" and a_["rel_units"]["started_week"] == 122 and a_["rel_units"]["since_week"] == 123)
finally:
    os.chdir(HERE)
    shutil.rmtree(tmp, ignore_errors=True)
print(f"\nall {ok_count} predict/monitor checks passed")
