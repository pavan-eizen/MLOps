"""Send the worst-forecast rows of a scored week to Label Studio, so an analyst can record WHY (promo surge, demand drop, ...).

    python stack/label_review.py --week 126 --predictions stack/data/demo/work/predictions --data stack/data/demo/work/hist_actual.csv

Creates (once) the project "Forecast error review" and imports one task per bad row. The analyst's answer is the cause label; export it
later (Label Studio > Export) and use it as a tag on the retrain decision.
"""
import argparse
import os
from pathlib import Path

import pandas as pd
import requests

URL = os.environ.get("LABEL_STUDIO_URL", "http://127.0.0.1:8080")
TOKEN = os.environ.get("LABEL_STUDIO_USER_TOKEN", "forecast-demo-token")
H = {"Authorization": f"Token {TOKEN}"}
CONFIG = """<View>
  <Header value="Week $week | store $store | product $product"/>
  <Text name="summary" value="$summary"/>
  <Choices name="cause" toName="summary" choice="single" showInline="true">
    <Choice value="promo surge / promo change"/><Choice value="demand drop"/><Choice value="demand spike / holiday"/>
    <Choice value="price change"/><Choice value="stock-out / data issue"/><Choice value="unknown"/>
  </Choices>
</View>"""


def project_id() -> int:
    for p in requests.get(f"{URL}/api/projects", headers=H, timeout=10).json().get("results", []):
        if p["title"] == "Forecast error review":
            return p["id"]
    r = requests.post(f"{URL}/api/projects", headers=H, timeout=10,
                      json={"title": "Forecast error review", "label_config": CONFIG})
    r.raise_for_status()
    return r.json()["id"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--week", type=int, required=True)
    ap.add_argument("--predictions", required=True, help="folder with week_N.csv forecasts")
    ap.add_argument("--data", required=True, help="sales csv that contains the actuals for that week")
    ap.add_argument("--top", type=int, default=15)
    a = ap.parse_args()
    pred = pd.read_csv(Path(a.predictions) / f"week_{a.week}.csv")
    act = pd.read_csv(a.data)
    act = act[act.week == a.week][["store_id", "product_id", "units"]]
    df = pred.merge(act, on=["store_id", "product_id"])
    df["err"] = (df.pred - df.units)
    worst = df.reindex(df.err.abs().sort_values(ascending=False).index).head(a.top)
    tasks = [{"data": {"week": a.week, "store": int(r.store_id), "product": int(r.product_id),
                       "summary": f"forecast {r.pred:.0f} units, actual {r.units:.0f} (error {r.err:+.0f})"}} for r in worst.itertuples()]
    pid = project_id()
    r = requests.post(f"{URL}/api/projects/{pid}/import", headers=H, json=tasks, timeout=30)
    r.raise_for_status()
    print(f"imported {len(tasks)} tasks into project {pid}: {URL}/projects/{pid}")


if __name__ == "__main__":
    main()
