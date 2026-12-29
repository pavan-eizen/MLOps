"""Stage 11 tests (serving/app.py). Uses a THROWAWAY MLflow registry in a temp folder and a real server on a free
port - the real registry is only never written to.  Run: python -m serving.test_app"""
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

import pandas as pd
import uvicorn

from inference import predict as P
from promotion import gate, golden
from serving.app import create_app
from training.train_tracked import track_run

HERE = Path(__file__).resolve().parents[1]
SALES = Path(os.environ.get("MLOPS_TEST_SALES", HERE / "work" / "sales.csv"))
sales = pd.read_csv(SALES)
ok_count = 0


def check(name, cond, extra=""):
    global ok_count
    print(("PASS " if cond else "FAIL "), name, extra)
    assert cond, name
    ok_count += 1


def call(base, path, body=None, raw=None, ctype=None):
    data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
    headers = {"Content-Type": ctype or "application/json"} if data is not None else {}
    req = urllib.request.Request(base + path, data=data, headers=headers, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req) as r:
            return r.status, r.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def j(resp):
    return json.loads(resp[1])


def multipart(name, content):
    b = uuid.uuid4().hex
    body = (f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{name}"\r\nContent-Type: text/csv\r\n\r\n{content}\r\n--{b}--\r\n').encode()
    return body, f"multipart/form-data; boundary={b}"


tmp = Path(tempfile.mkdtemp())
server = None
try:
    os.chdir(tmp)                                    # MLflow writes artifacts to ./mlruns -> keep them in the temp folder
    uri = f"sqlite:///{tmp / 'test.db'}"
    track_run(sales, "test", tracking_uri=uri)
    gate.run_gate(uri, golden.load_golden(training_sales=sales), tmp / "reports", meta=golden.golden_meta("v1"))

    app = create_app(tracking_uri=uri, sales_path=SALES)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.05)
    base = f"http://127.0.0.1:{port}"

    st, body = call(base, "/")
    check("page: served at /", st == 200 and b"Weekly forecast" in body)
    check("health: ok", j(call(base, "/api/health")) == {"status": "ok", "model_version": "1"})
    m = j(call(base, "/api/model"))
    check("model: champion v1, forecasting week 121, golden WMAPE from the gate tag",
          m["version"] == "1" and m["forecast_week"] == 121 and abs(m["golden_wmape"] - 18.24) < 0.01 and m["golden_version"] == "v1")
    o = j(call(base, "/api/options"))
    check("options: 20 stores, 30 products with a base price", len(o["stores"]) == 20 and len(o["products"]) == 30 and all(p["base_price"] > 0 for p in o["products"]))

    item = {"store_id": 3, "product_id": 5, "promo_flag": 0, "price": 6.0}
    r = j(call(base, "/api/forecast", {"items": [item]}))
    f = r["forecasts"][0]
    # same answer as the weekly script path (full history, same model)
    model, _ = P.load_champion(uri)
    direct = P.make_forecast(model, sales, pd.DataFrame([item]), 121).pred.iloc[0]
    check("forecast: one item, same value as inference.predict", r["week"] == 121 and abs(f["forecast_units"] - direct) < 0.01,
          f"{f['forecast_units']} vs {direct:.2f}")
    promo = j(call(base, "/api/forecast", {"items": [{**item, "promo_flag": 1, "price": 5.1}]}))["forecasts"][0]["forecast_units"]
    check("forecast: a promotion at a lower price lifts the forecast", promo > f["forecast_units"], f"{promo} > {f['forecast_units']}")

    plan = pd.DataFrame([{"store_id": s_, "product_id": p, "promo_flag": 0, "price": 5.0} for s_ in range(1, 21) for p in range(1, 31)])
    big = j(call(base, "/api/forecast", {"items": plan.to_dict("records")}))
    check("forecast: all 600 store-products", big["count"] == 600 and big["total_units"] > 0 and all(x["forecast_units"] >= 0 for x in big["forecasts"]))

    check("errors: unknown store -> 422 'no history'", call(base, "/api/forecast", {"items": [{**item, "store_id": 99}]})[0] == 422
          and "no history" in j(call(base, "/api/forecast", {"items": [{**item, "store_id": 99}]}))["detail"])
    check("errors: duplicate rows -> 422", call(base, "/api/forecast", {"items": [item, item]})[0] == 422)
    check("errors: promo_flag 2 -> 422", call(base, "/api/forecast", {"items": [{**item, "promo_flag": 2}]})[0] == 422)
    check("errors: price <= 0 -> 422", call(base, "/api/forecast", {"items": [{**item, "price": 0}]})[0] == 422)
    check("errors: empty list -> 422", call(base, "/api/forecast", {"items": []})[0] == 422)

    body, ct = multipart("plan.csv", plan.head(40).to_csv(index=False))
    up = call(base, "/api/forecast/upload", raw=body, ctype=ct)
    check("upload: a plan csv is forecast", up[0] == 200 and j(up)["count"] == 40)
    body, ct = multipart("plan.csv", plan.head(5).drop(columns="price").to_csv(index=False))
    bad = call(base, "/api/forecast/upload", raw=body, ctype=ct)
    check("upload: missing column -> 422", bad[0] == 422 and "missing columns" in j(bad)["detail"])

    h = j(call(base, "/api/history?store_id=3&product_id=5&weeks=12"))
    check("history: last 12 weeks, ending at week 120", len(h["history"]) == 12 and h["history"][-1]["week"] == 120)
    check("history: unknown series -> 404", call(base, "/api/history?store_id=99&product_id=5")[0] == 404)

    rl = j(call(base, "/api/reload", {}))
    check("reload: keeps working and reports the version", rl["model_version"] == "1" and rl["forecast_week"] == 121)
finally:
    if server:
        server.should_exit = True
    os.chdir(HERE)
    shutil.rmtree(tmp, ignore_errors=True)
print(f"\nall {ok_count} serving checks passed")
