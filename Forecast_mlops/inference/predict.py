"""Stage 5a - INFERENCE: forecast next week with the current `champion` model and SAVE the forecast.

Weekly, BEFORE the real sales are known:
    python -m inference.predict --plan work/plan_week_161.csv
        plan = the week you forecast: store_id, product_id, promo_flag, price  (known in advance by the business)
Demo only (this project's data is synthetic):
    python -m inference.predict --synthetic-plan

What it does
    1. loads models:/weekly_forecast@champion
    2. checks the history is clean (same validator as training) and the week to forecast is exactly ONE week after it
       (the model uses lag_1, so it can only forecast the week right after the last actual)
    3. adds rows for that week with units empty, builds the same features as training, predicts, clips at 0
    4. saves work/predictions/week_<N>.csv with the model version and a timestamp. A saved forecast is never overwritten:
       monitor.py needs it later to score the forecast against the real sales.
"""
import argparse
import os
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from ingestion.data_gen import make_sales
from features.features import FEATURES, KEYS, build_features
from monitoring import drift
from validation.validate import validate

HERE = Path(__file__).resolve().parents[1]
PRED_DIR = HERE / "work" / "predictions"
MODEL_NAME = os.environ.get("MLFLOW_MODEL_NAME", "weekly_forecast")
PLAN_COLS = [*KEYS, "promo_flag", "price"]
SALES_COLS = [*KEYS, "week", "units", "price", "promo_flag"]


def build_inputs(history: pd.DataFrame, plan: pd.DataFrame, week: int) -> pd.DataFrame:
    """Feature rows for `week` (one per plan row), built only from `history` + the planned promo/price."""
    if week != int(history.week.max()) + 1:
        raise SystemExit(f"can only forecast the week right after the history: history ends at week "
                         f"{int(history.week.max())}, asked for week {week}")
    report = validate(history)
    if not report["ok"]:
        raise SystemExit(f"history is not clean, not predicting: {report['hard_failures']}")
    missing = [c for c in PLAN_COLS if c not in plan.columns]
    if missing:
        raise SystemExit(f"plan is missing columns: {missing}")
    if plan.duplicated(KEYS).any():
        raise SystemExit("plan has duplicate (store, product) rows")
    if plan[PLAN_COLS].isna().any().any():
        raise SystemExit("plan has empty values")
    known = history[KEYS].drop_duplicates()
    unknown = plan[KEYS].merge(known, how="left", indicator=True).query("_merge == 'left_only'")
    if len(unknown):
        raise SystemExit(f"{len(unknown)} plan rows are store-products with no history - this model cannot forecast them")

    rows = plan[PLAN_COLS].astype({"store_id": int, "product_id": int, "promo_flag": int, "price": float}).assign(week=week, units=np.nan)
    feats = build_features(pd.concat([history[SALES_COLS], rows[SALES_COLS]], ignore_index=True))
    x = feats[feats.week == week].reset_index(drop=True)
    short = x[FEATURES].isna().any(axis=1)
    if short.any():
        raise SystemExit(f"{int(short.sum())} store-products have less than 52 weeks of history (no lag_52) - cannot forecast them")
    return x


def make_forecast(model, history: pd.DataFrame, plan: pd.DataFrame, week: int) -> pd.DataFrame:
    x = build_inputs(history, plan, week)
    pred = np.clip(model.predict(x[FEATURES]), 0, None)
    return x[[*KEYS, "week"]].assign(pred=pred)


def save_forecast(forecast: pd.DataFrame, version, week: int, pred_dir: Path | None = None) -> Path:
    d = pred_dir or PRED_DIR
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"week_{week}.csv"
    if path.exists():
        raise SystemExit(f"{path.name} already exists - a saved forecast is a record and is never overwritten")
    forecast.assign(model_version=str(version), predicted_at=datetime.now(timezone.utc).isoformat(timespec="seconds")).to_csv(path, index=False)
    return path


def load_champion(tracking_uri: str):
    mlflow.set_tracking_uri(tracking_uri)
    try:
        version = MlflowClient().get_model_version_by_alias(MODEL_NAME, "champion").version
    except Exception:
        raise SystemExit("no champion model yet - train and pass the gate first")
    return mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{version}"), version


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", help="csv with store_id, product_id, promo_flag, price for the week to forecast")
    ap.add_argument("--synthetic-plan", action="store_true", help="DEMO: generate the plan from the synthetic data generator")
    ap.add_argument("--last-week-plan", action="store_true", help="reuse the latest history price and promo for every store-product")
    ap.add_argument("--week", type=int, default=None, help="week to forecast (default: the week after the history)")
    ap.add_argument("--data", default=str(HERE / "work" / "sales.csv"))
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{HERE / 'work' / 'mlflow.db'}"))
    a = ap.parse_args()

    history = pd.read_csv(a.data)
    week = a.week or int(history.week.max()) + 1
    if a.synthetic_plan:
        plan = make_sales(week, week, noise_seed=week)[PLAN_COLS]          # demo: units are dropped, only promo/price are used
    elif a.last_week_plan:
        plan = history.loc[history.week == int(history.week.max()), PLAN_COLS].copy()
    elif a.plan:
        plan = pd.read_csv(a.plan)
    else:
        raise SystemExit("give --plan FILE, --last-week-plan, or --synthetic-plan for the demo")

    # drift check on the PLAN, before forecasting: warns, never blocks (the forecast is still made and saved)
    for f, r in drift.check_plan(history, plan).items():
        flag = "" if r["status"] == "stable" else "  <-- unusual, forecast with care"
        print(f"drift check | {f}: PSI {r['psi']:.3f} ({r['status']}) | usual mean {r['ref_mean']:.3f}, planned {r['cur_mean']:.3f}{flag}")

    model, version = load_champion(a.tracking_uri)
    forecast = make_forecast(model, history, plan, week)
    path = save_forecast(forecast, version, week)
    print(f"champion v{version} | forecast for week {week}: {len(forecast):,} rows, total {forecast.pred.sum():,.0f} units -> {path}")
    p = drift.forecast_vs_recent(forecast.pred.sum(), history)
    print(f"drift check | forecast total is {p['ratio']:.0%} of the recent weekly average ({p['recent_weekly_avg']:,.0f}) ({p['status']})"
          + ("  <-- unusual, check the plan" if p["status"] != "stable" else ""))


if __name__ == "__main__":
    main()
