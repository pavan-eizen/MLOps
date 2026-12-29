"""Tests for the Model health page (serving/health.py + the /api/monitor/* endpoints). Uses a THROWAWAY MLflow registry in a temp
folder; the real registry, sales.csv and work/predictions are only read (sales.csv) and never written.
Run: python -m serving.test_health"""
import json
import os
import shutil
import socket
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

import numpy as np
import pandas as pd
import uvicorn

from monitoring import monitor
from promotion import gate, golden
from serving import health as H
from serving.app import create_app
from training.train_tracked import track_run

HERE = Path(__file__).resolve().parents[1]
base_sales = pd.read_csv(os.environ.get("MLOPS_TEST_SALES", HERE / "work" / "sales.csv"))
base_sales = base_sales[base_sales.week <= 120]
ok_count = 0


def check(name, cond, extra=""):
    global ok_count
    print(("PASS " if cond else "FAIL "), name, extra)
    assert cond, name
    ok_count += 1


def call(base, path, raw=None, ctype=None):
    req = urllib.request.Request(base + path, data=raw, headers={"Content-Type": ctype} if raw else {}, method="POST" if raw else "GET")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def j(resp):
    return json.loads(resp[1])


def multipart(content):
    b = uuid.uuid4().hex
    return (f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="p.csv"\r\nContent-Type: text/csv\r\n\r\n{content}\r\n--{b}--\r\n').encode(), \
        f"multipart/form-data; boundary={b}"


def future_weeks(first, last):
    """Real-looking sales for weeks first..last: the same week one year earlier."""
    return pd.concat([base_sales[base_sales.week == w - 52].assign(week=w) for w in range(first, last + 1)], ignore_index=True)


def save_forecast(pred_dir, sales, week, factor, version="1", seed=0):
    """A saved forecast = the actual units times `factor` and a little noise (what predict.py would have written)."""
    a = sales[sales.week == week][["store_id", "product_id", "week", "units"]].copy()
    noise = np.random.default_rng(seed + week).lognormal(0, 0.2, len(a))
    a["pred"] = a.units * factor * noise
    a["model_version"] = version
    a.drop(columns="units").to_csv(pred_dir / f"week_{week}.csv", index=False)


tmp = Path(tempfile.mkdtemp())
server = None
try:
    os.chdir(tmp)
    uri = f"sqlite:///{tmp / 'test.db'}"
    (tmp / "work" / "predictions").mkdir(parents=True)
    pred_dir = tmp / "work" / "predictions"
    track_run(base_sales, "test", tracking_uri=uri)
    gate.run_gate(uri, golden.load_golden(training_sales=base_sales), tmp / "reports", meta=golden.golden_meta("v1"))
    ref = monitor.reference_wmape("1", uri, None)

    # --- 4 healthy weeks (forecast = actual x noise, no bias)
    sales = pd.concat([base_sales, future_weeks(121, 126)], ignore_index=True)
    for w in range(121, 125):
        save_forecast(pred_dir, sales, w, 1.0)
        pred = pd.read_csv(pred_dir / f"week_{w}.csv")
        monitor.log_week(monitor.score_week(pred[["store_id", "product_id", "week", "pred"]], sales, w), "1", uri, monitor.drift_for_week(sales, w))

    o = H.overview(uri, "1", sales, pred_dir)
    check("overview: healthy model -> HEALTHY with 4 scored weeks", o["status"] == "HEALTHY" and len(o["weeks"]) == 4, f"{o['status']} / {o['headline']}")
    check("overview: reference is the gate tag", abs(o["reference_wmape"] - ref) < 1e-9 and not any(r["fired"] for r in o["rules"]))
    check("overview: PSI history is included", len(o["psi"]) == 4 and "price_ratio" in o["psi"][0])
    json.dumps(o, allow_nan=False)                                                        # must be valid JSON

    # --- one bad week only: WATCH, not RETRAIN (the rules need 2 weeks in a row)
    save_forecast(pred_dir, sales, 125, 1.5)
    pred = pd.read_csv(pred_dir / "week_125.csv")
    monitor.log_week(monitor.score_week(pred[["store_id", "product_id", "week", "pred"]], sales, 125), "1", uri, monitor.drift_for_week(sales, 125))
    o = H.overview(uri, "1", sales, pred_dir)
    check("overview: one bad week -> WATCH, no rule fired", o["status"] == "WATCH" and not any(r["fired"] for r in o["rules"]), o["status"])

    # --- two bad weeks in a row: RETRAIN, with triage attached
    save_forecast(pred_dir, sales, 126, 1.5)
    pred = pd.read_csv(pred_dir / "week_126.csv")
    monitor.log_week(monitor.score_week(pred[["store_id", "product_id", "week", "pred"]], sales, 126), "1", uri, monitor.drift_for_week(sales, 126))
    o = H.overview(uri, "1", sales, pred_dir)
    fired = {r["rule"] for r in o["rules"] if r["fired"]}
    check("overview: two bad weeks -> RETRAIN, accuracy + bias rules fired", o["status"] == "RETRAIN" and {"accuracy", "bias"} <= fired, f"{o['status']} {fired}")
    check("overview: triage ran and gives a verdict + next steps", o["triage"].get("verdict") in {"REAL_SHIFT", "UNEXPLAINED", "LOCALIZED", "DATA_ISSUE"} and o["advice"],
          o["triage"].get("verdict"))
    check("overview: same decision as monitor.decide", monitor.decide(monitor.scored_weeks("1", uri), ref)[0] == "retrain")

    # --- bad data in the flagged weeks: triage must say DATA_ISSUE and the page must say do NOT retrain
    dirty = sales.copy()
    dirty.loc[dirty.index[(dirty.week == 126)][:50], "units"] = -5
    o2 = H.overview(uri, "1", dirty, pred_dir)
    check("overview: negative units in the flagged week -> DATA_ISSUE, 'do NOT retrain'",
          o2["triage"]["verdict"] == "DATA_ISSUE" and "NOT retrain" in o2["headline"], o2["headline"])

    # --- nothing logged for an unknown version / read-only check
    n = H.overview(uri, "99", sales, pred_dir)
    check("overview: version with no monitoring run -> NO_DATA", n["status"] == "NO_DATA")
    check("read-only: the overview did not create a monitoring run for v99",
          not [r for r in monitor.MlflowClient().search_runs([monitor.MlflowClient().get_experiment_by_name(monitor.EXPERIMENT).experiment_id],
                                                              filter_string="tags.model_version = '99'")])

    # --- check_week
    c = H.check_week(uri, 124, sales, pred_dir)
    check("check_week: a good week passes every check", all(x["ok"] for x in c["checks"]) and c["week"] == 124, str([x["detail"] for x in c["checks"]]))
    c = H.check_week(uri, 126, sales, pred_dir)
    check("check_week: the biased week fails accuracy and bias", [x["ok"] for x in c["checks"]][:2] == [False, False] and c["bias"] > 30)
    check("check_week: stores listed worst first", c["by_store"][0]["wmape"] >= c["by_store"][-1]["wmape"] and len(c["by_store"]) == 20)
    try:
        H.check_week(uri, 130, sales, pred_dir); check("check_week: missing forecast raises", False)
    except LookupError:
        check("check_week: missing forecast raises LookupError", True)
    pred_dir.joinpath("week_127.csv").write_text(pred_dir.joinpath("week_126.csv").read_text().replace("126", "127"))
    try:
        H.check_week(uri, 127, sales, pred_dir); check("check_week: no actuals raises", False)
    except LookupError as e:
        check("check_week: forecast without actuals raises LookupError", "not in sales.csv" in str(e))
    wk = H.forecast_weeks(sales, pred_dir)
    check("forecast_weeks: lists 121..127, only 127 has no actuals", [w["week"] for w in wk] == list(range(121, 128)) and [w["has_actuals"] for w in wk] == [True] * 6 + [False])
    pred_dir.joinpath("week_127.csv").unlink()

    # --- plan_check (pure)
    plan_ok = base_sales[base_sales.week == 120][["store_id", "product_id", "promo_flag", "price"]]
    pc = H.plan_check(base_sales, plan_ok, float(base_sales[base_sales.week == 120].units.sum()))
    check("plan_check: last week's own plan looks normal", pc["status"] == "OK", str(pc["flagged"]))
    weird = plan_ok.assign(promo_flag=1, price=plan_ok.price * 0.5)
    pc = H.plan_check(base_sales, weird, float(base_sales[base_sales.week == 120].units.sum()) * 3)
    check("plan_check: everything on a 50% promotion + 3x forecast is flagged", pc["status"] == "WATCH" and {"price_ratio", "promo_flag", "forecast_total"} <= set(pc["flagged"]), str(pc["flagged"]))
    json.dumps(pc, allow_nan=False)

    # --- HTTP
    sales_path = tmp / "work" / "sales.csv"
    sales.to_csv(sales_path, index=False)
    app = create_app(tracking_uri=uri, sales_path=sales_path)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    b = f"http://127.0.0.1:{port}"

    st, body = call(b, "/health")
    check("http: /health serves the page", st == 200 and b"Model health" in body)
    st, body = call(b, "/")
    check("http: forecast page links to the health page", st == 200 and b'href="/health"' in body)
    v = j(call(b, "/api/monitor/versions"))
    check("http: versions lists v1 as champion with its gate result", v["champion"] == "1" and v["versions"][0]["aliases"] == ["champion"]
          and v["versions"][0]["gate_passed"] == "True" and abs(v["versions"][0]["golden_wmape"] - ref) < 1e-9)
    ov = j(call(b, "/api/monitor/overview"))
    check("http: overview defaults to the champion and reports RETRAIN", ov["version"] == "1" and ov["status"] == "RETRAIN")
    check("http: weeks endpoint", len(j(call(b, "/api/monitor/weeks"))["weeks"]) == 6)
    check("http: week 124 scores", j(call(b, "/api/monitor/week/124"))["week"] == 124)
    check("http: unknown week -> 404", call(b, "/api/monitor/week/999")[0] == 404)
    ex = call(b, "/api/example-plan")
    check("http: example plan is a csv with every store-product", ex[0] == 200 and len(ex[1].decode().strip().splitlines()) == 601)
    body_, ct = multipart(ex[1].decode())
    pc = j(call(b, "/api/plan-check", raw=body_, ctype=ct))
    check("http: plan-check on the example plan answers with a forecast total", pc["rows"] == 600 and pc["forecast_total"] > 0 and pc["status"] == "OK" and pc["week"] == 127,
          f"{pc['status']} {pc['flagged']}")
    body_, ct = multipart("store_id,product_id\n1,1\n")
    bad = call(b, "/api/plan-check", raw=body_, ctype=ct)
    check("http: plan-check missing columns -> 422", bad[0] == 422 and "missing columns" in j(bad)["detail"])
    check("http: the registry was not changed by any of this", [m["aliases"] for m in H.model_versions(uri)] == [["champion"]])
finally:
    if server:
        server.should_exit = True
    os.chdir("/")
    shutil.rmtree(tmp, ignore_errors=True)

print(f"\nALL {ok_count} CHECKS PASSED")
