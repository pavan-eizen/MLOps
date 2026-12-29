"""Stage 5b - MONITORING: score a saved forecast against the real sales and say whether the model still deserves to stay.

Weekly, AFTER the real sales of the forecast week were validated and appended to work/sales.csv:
    python -m monitoring.monitor --week 161
Exit code 0 = OK (keep the champion), 2 = retrain recommended. It never retrains by itself.

What it does
    1. reads work/predictions/week_<N>.csv (written by predict.py) and the actual units of that week
    2. computes WMAPE and bias (overall and by store) and the WMAPE of the naive "same as last week" forecast
    3. logs them to MLflow, experiment `weekly_forecast_monitoring`: ONE run per model version, each week is a step of it,
       so wmape, bias, baseline_wmape and the input-drift PSI (psi_price_ratio, psi_promo_flag, psi_rel_units, see drift.py)
       show as lines over weeks in the MLflow UI. Re-running the same week does not log it twice.
    4. applies the retrain rules to the latest weeks OF THAT SAME MODEL VERSION (versions are never mixed)

Retrain rules (starting values, tune on real data). A rule fires only when it is breached in EACH of the last PERSIST weeks,
so one odd week (a holiday, a data glitch) does not trigger a retrain:
    accuracy : weekly WMAPE > reference + WMAPE_MARGIN points. reference = the WMAPE the model scored on its golden set
               (tag `gate_golden_wmape` on the model version, written by gate.py)
    bias     : |weekly bias| > BIAS_LIMIT %   (same limit the gate uses)
    baseline : weekly WMAPE is not better than "same as last week" on the same week
"""
import argparse
import os
import sys
from pathlib import Path

import time

import mlflow
import pandas as pd
from mlflow import MlflowClient
from mlflow.entities import Metric

from common import metrics as M
from features.features import KEYS
from monitoring import drift, metrics_push

HERE = Path(__file__).resolve().parents[1]
PRED_DIR = HERE / "work" / "predictions"
MODEL_NAME = os.environ.get("MLFLOW_MODEL_NAME", "weekly_forecast")
EXPERIMENT = os.environ.get("MLFLOW_MONITORING_EXPERIMENT", "weekly_forecast_monitoring")
WMAPE_MARGIN = 3.0      # WMAPE points above the reference
BIAS_LIMIT = 5.0        # percent
PERSIST = 2             # consecutive weeks a rule must be breached
WINDOW = 4              # weeks in the rolling average that is only REPORTED


def score_week(pred: pd.DataFrame, sales: pd.DataFrame, week: int) -> dict:
    """Join forecast to actuals and score it. Refuses to score if any actual is missing."""
    actual = sales.loc[sales.week == week, [*KEYS, "units"]]
    prev = sales.loc[sales.week == week - 1, [*KEYS, "units"]].rename(columns={"units": "last_week"})
    j = pred.merge(actual, on=KEYS, how="left").merge(prev, on=KEYS, how="left")
    if j.units.isna().any():
        raise SystemExit(f"actuals for week {week} are missing for {int(j.units.isna().sum())} forecast rows - append the real sales first")
    out = {"week": week, "rows": len(j), "wmape": M.wmape(j.units, j.pred), "bias": M.bias(j.units, j.pred),
           "by_store": M.wmape_by_group(j, "store_id", "units", "pred").to_dict()}
    out["baseline_wmape"] = M.wmape(j.units, j.last_week) if j.last_week.notna().all() else float("nan")
    return out


def decide(weeks: list[dict], reference: float) -> tuple[str, list[str], float | None]:
    """Pure function. weeks = per-week dicts (week, wmape, bias, baseline_wmape) of ONE model version.
    Returns ("ok" | "retrain", reasons, rolling WMAPE over the last WINDOW weeks)."""
    weeks = sorted(weeks, key=lambda w: w["week"])
    rolling = sum(w["wmape"] for w in weeks[-WINDOW:]) / len(weeks[-WINDOW:]) if weeks else None
    if len(weeks) < PERSIST:
        return "ok", [f"only {len(weeks)} scored week(s) for this model so far (rules need {PERSIST})"], rolling
    last = weeks[-PERSIST:]
    rules = {
        f"accuracy: WMAPE above {reference + WMAPE_MARGIN:.1f}% (reference {reference:.1f}% + {WMAPE_MARGIN} pts)":
            all(w["wmape"] > reference + WMAPE_MARGIN for w in last),
        f"bias: |bias| above {BIAS_LIMIT}% in the same direction": (all(w["bias"] > BIAS_LIMIT for w in last)
                                                                    or all(w["bias"] < -BIAS_LIMIT for w in last)),
        "baseline: no better than 'same as last week'": all(w["wmape"] >= w["baseline_wmape"] for w in last),
    }
    reasons = [f"{r} in each of the last {PERSIST} weeks (weeks {[w['week'] for w in last]})" for r, hit in rules.items() if hit]
    return ("retrain" if reasons else "ok"), reasons, rolling


ACCURACY_KEYS = ("wmape", "bias", "baseline_wmape")
PSI_KEYS = tuple(f"psi_{f}" for f in drift.ALL_FEATURES)      # covariate: psi_price_ratio, psi_promo_flag | prior: psi_rel_units
CONCEPT_KEYS = tuple(f"psi_concept_{s}" for s in drift.SEGMENTS)   # concept: psi_concept_promo, psi_concept_regular (last 4 weeks pooled)
DEPTH_KEY = "psi_promo_depth"                                      # covariate: how deep the promotions are (promo rows, last 4 weeks pooled)


def drift_for_week(sales: pd.DataFrame, week: int) -> dict:
    """Weekly drift numbers for the ACTUAL data of `week`:
       covariate + prior  : PSI of this week against the 52 weeks before it
       concept            : PSI of the units WITHIN promo / regular rows, last CONCEPT_WINDOW weeks pooled, against the 52 weeks before them
    {} when there is not a full year of history before the week."""
    before = sales[sales.week < week]
    if before.empty or before.week.nunique() < drift.REFERENCE_WEEKS:
        return {}
    out = {f"psi_{f}": r["psi"] for f, r in drift.compare(drift.Reference(before), sales[sales.week == week]).items()}
    start = week - drift.CONCEPT_WINDOW + 1
    older = sales[sales.week < start]
    if older.week.nunique() >= drift.REFERENCE_WEEKS:
        window = sales[(sales.week >= start) & (sales.week <= week)]
        older_ref = drift.Reference(older)
        out.update({f"psi_concept_{s}": r["psi"] for s, r in drift.compare_concept(older_ref, window).items()})
        depth = drift.compare_depth(older_ref, window)
        if depth:
            out[DEPTH_KEY] = depth["psi"]
    return out


def _monitoring_run(client: MlflowClient, version: str) -> str:
    """ONE long-lived run per model version: every week is a `step` of it, so MLflow draws each metric as a line over weeks."""
    exp = client.get_experiment_by_name(EXPERIMENT) or client.get_experiment(client.create_experiment(EXPERIMENT))
    found = client.search_runs([exp.experiment_id], filter_string=f"tags.model_version = '{version}'")
    if found:
        return found[0].info.run_id
    run = client.create_run(exp.experiment_id, run_name=f"monitoring_v{version}", tags={"model_version": str(version)})
    client.set_terminated(run.info.run_id)                 # nothing keeps it open; later weeks are added to the finished run
    return run.info.run_id


def log_week(score: dict, version: str, tracking_uri: str, psi: dict | None = None) -> bool:
    """Record one scored week (accuracy + input-drift PSI) as step `week` of this model version's monitoring run.
    Returns False (and logs nothing) if this model/week was already recorded."""
    mlflow.set_tracking_uri(tracking_uri)
    c = MlflowClient()
    run_id = _monitoring_run(c, version)
    if any(m.step == score["week"] for m in c.get_metric_history(run_id, "wmape")):
        return False
    now = int(time.time() * 1000)
    values = {**{k: score[k] for k in ACCURACY_KEYS}, **(psi or {})}
    c.log_batch(run_id, metrics=[Metric(k, float(v), now, score["week"]) for k, v in values.items()])
    c.log_dict(run_id, score["by_store"], f"wmape_by_store/week_{score['week']}.json")
    return True


def _history(version: str, tracking_uri: str, keys: tuple) -> dict:
    """{week: {metric: value}} read back from the version's monitoring run."""
    mlflow.set_tracking_uri(tracking_uri)
    c = MlflowClient()
    exp = c.get_experiment_by_name(EXPERIMENT)
    found = c.search_runs([exp.experiment_id], filter_string=f"tags.model_version = '{version}'") if exp else []
    out: dict = {}
    for k in keys:
        for m in (c.get_metric_history(found[0].info.run_id, k) if found else []):
            out.setdefault(m.step, {})[k] = m.value
    return out


def scored_weeks(version: str, tracking_uri: str) -> list[dict]:
    h = _history(version, tracking_uri, ACCURACY_KEYS)
    return [{"week": w, **v} for w, v in sorted(h.items()) if all(k in v for k in ACCURACY_KEYS)]


def drift_weeks(version: str, tracking_uri: str) -> list[dict]:
    """The logged weekly PSI in the shape drift.assess expects."""
    h = _history(version, tracking_uri, PSI_KEYS)
    return [{"week": w, **{k.removeprefix("psi_"): {"psi": v[k], "status": drift.status(v[k])} for k in PSI_KEYS if k in v}}
            for w, v in sorted(h.items())]


def reference_wmape(version: str, tracking_uri: str, override: float | None) -> float:
    if override is not None:
        return override
    mlflow.set_tracking_uri(tracking_uri)
    tag = MlflowClient().get_model_version(MODEL_NAME, str(version)).tags.get("gate_golden_wmape")
    if tag is None:
        raise SystemExit(f"model v{version} has no gate_golden_wmape tag (it never went through the gate) - pass --reference")
    return float(tag)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--week", type=int, required=True, help="the forecast week to score")
    ap.add_argument("--data", default=str(HERE / "work" / "sales.csv"))
    ap.add_argument("--reference", type=float, default=None, help="reference WMAPE (default: the model's gate_golden_wmape tag)")
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{HERE / 'work' / 'mlflow.db'}"))
    a = ap.parse_args()

    path = PRED_DIR / f"week_{a.week}.csv"
    if not path.exists():
        raise SystemExit(f"no saved forecast for week {a.week} ({path}) - run predict.py before the week happens")
    pred = pd.read_csv(path)
    versions = pred.model_version.astype(str).unique()
    if len(versions) != 1:
        raise SystemExit(f"forecast file mixes model versions {list(versions)}")
    version = versions[0]

    sales = pd.read_csv(a.data)
    s = score_week(pred[[*KEYS, "week", "pred"]], sales, a.week)
    psi = drift_for_week(sales, a.week)
    new = log_week(s, version, a.tracking_uri, psi)
    ref = reference_wmape(version, a.tracking_uri, a.reference)
    action, reasons, rolling = decide(scored_weeks(version, a.tracking_uri), ref)
    flags = None
    if psi:
        concept = {k.removeprefix("psi_concept_"): {"psi": psi[k], "status": drift.status(psi[k])} for k in CONCEPT_KEYS if k in psi}
        depth = {"psi": psi[DEPTH_KEY], "status": drift.status(psi[DEPTH_KEY])} if DEPTH_KEY in psi else None
        flags = drift.classify(drift.assess(drift_weeks(version, a.tracking_uri)), concept, depth)
    metrics_push.push(version, s, ref, action, psi, flags)           # no-op unless PUSHGATEWAY_URL is set

    print(f"week {a.week} | model v{version} | WMAPE {s['wmape']:.2f}% | bias {s['bias']:+.2f}% | "
          f"same-as-last-week WMAPE {s['baseline_wmape']:.2f}% | " + ("logged" if new else "already logged"))
    print(f"reference WMAPE {ref:.2f}% | rolling {WINDOW}-week WMAPE {rolling:.2f}%")
    if psi:
        show = lambda keys: " | ".join(f"{k.removeprefix('psi_').removeprefix('concept_')} {psi[k]:.3f} ({drift.status(psi[k])})" for k in keys if k in psi)
        print(f"drift this week | covariate P(x): {show(PSI_KEYS[:2])} | prior P(y): {show(PSI_KEYS[2:])}")
        print(f"                | concept P(y|x), last {drift.CONCEPT_WINDOW} weeks: {show(CONCEPT_KEYS) or 'not enough history'}"
              + (f" | promo depth {psi[DEPTH_KEY]:.3f} ({drift.status(psi[DEPTH_KEY])})" if DEPTH_KEY in psi else ""))
        concept = {k.removeprefix("psi_concept_"): {"psi": psi[k], "status": drift.status(psi[k])} for k in CONCEPT_KEYS if k in psi}
        depth = {"psi": psi[DEPTH_KEY], "status": drift.status(psi[DEPTH_KEY])} if DEPTH_KEY in psi else None
        for d in drift.classify(drift.assess(drift_weeks(version, a.tracking_uri)), concept, depth):
            print(f"  EARLY WARNING [{d['level']}] {d['type'].replace('_', ' ')} drift: {d['evidence']}\n    {d['meaning']}\n    -> {d['action']}")
    else:
        print(f"input drift: not computed (needs {drift.REFERENCE_WEEKS} weeks of history before week {a.week})")
    print("RETRAIN RECOMMENDED" if action == "retrain" else "OK - keep the champion")
    for r in reasons:
        print("  -", r)
    return 2 if action == "retrain" else 0


if __name__ == "__main__":
    sys.exit(main())
