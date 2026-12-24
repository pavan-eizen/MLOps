"""Stage 3 - the same training as train.py, but every run is RECORDED in MLflow.

What gets recorded per run:
    params   : model settings, split weeks, number of trees chosen
    metrics  : WMAPE/bias for the model AND both baselines, WMAPE by store (min/median/max)
    tags     : fingerprint (sha256) of the data file, git commit, validation result
    artifacts: per-store WMAPE table, the validation report
    model    : saved and registered as "weekly_forecast"; the new version gets alias `challenger`
Nothing is promoted to `champion` here - that decision belongs to Stage 4 (golden set + gate).

Run:  python -m training.train_tracked                          (trains on work/sales.csv)
      python -m training.train_tracked --data work/sales_2026-12-28.csv     (trains on a named data file)
Then: mlflow ui --backend-store-uri sqlite:///work/mlflow.db
"""
import argparse
import os
import hashlib
import subprocess
from pathlib import Path

import mlflow
import pandas as pd
from mlflow import MlflowClient

from training import train as T
from ingestion.data_gen import make_sales
from promotion.golden import golden_meta
from validation.validate import validate

HERE = Path(__file__).resolve().parents[1]
WORK = HERE / "work"
MODEL_NAME = "weekly_forecast"
EXPERIMENT_NAME = os.environ.get("MLFLOW_EXPERIMENT_NAME", "weekly_forecast")


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=HERE, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "no-git-commit"


def track_run(sales: pd.DataFrame, data_sha: str, params: dict | None = None, tracking_uri: str | None = None,
              run_name: str = "hgb_poisson", data_file: str = "unknown", val_weeks: int | None = None,
              test_weeks: int | None = None, golden_version: str | None = None, train_weeks: int | None = None):
    """Validate -> train -> record in MLflow -> register as a new version with alias `challenger`."""
    report = validate(sales)                         # Stage 2 gate: never train on data that fails validation
    if not report["ok"]:
        raise SystemExit(f"validation failed, not training: {report['hard_failures']}")
    used = params or T.PARAMS

    mlflow.set_tracking_uri(tracking_uri or os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{WORK / 'mlflow.db'}"))
    mlflow.set_experiment(EXPERIMENT_NAME)
    with mlflow.start_run(run_name=run_name) as run:
        model, best_iter, test, table, by_store, info = T.fit_and_evaluate(sales, used, val_weeks, test_weeks, train_weeks)

        mlflow.log_params({**used, "best_iter": best_iter, "train_end_week": info["train_end"], "val_end_week": info["val_end"],
                            "last_week": info["last_week"], "val_weeks": info["val_weeks"], "test_weeks": info["test_weeks"],
                            "train_weeks": info["train_weeks"],
                            "train_start": info["train_start"], "train_end": info["train_end"], "val_end": info["val_end"]})
        for _, r in table.iterrows():
            tag = {"Boosted trees": "model", "same as last week": "base_last_week", "same as 52 wks ago": "base_last_year"}[r["model"]]
            mlflow.log_metric(f"test_wmape_{tag}", r["WMAPE %"])
            mlflow.log_metric(f"test_bias_{tag}", r["bias %"])
        mlflow.log_metric("val_wmape_model", info["val_wmape"])
        mlflow.log_metrics({"store_wmape_min": by_store.min(), "store_wmape_median": by_store.median(),
                            "store_wmape_max": by_store.max()})
        mlflow.set_tags({"data_sha256": data_sha, "data_file": data_file, "git_commit": git_commit(), "holdout_golden": golden_version or "none",
                         "validation_ok": str(report["ok"]), "validation_warnings": str(len(report["warnings"]))})
        mlflow.log_dict(by_store.rename("wmape_pct").to_dict(), "wmape_by_store.json")
        mlflow.log_dict(report, "validation_report.json")

        info_m = mlflow.sklearn.log_model(model, name="model", registered_model_name=MODEL_NAME,
                                          input_example=test[T.FEATURES].head(3),
                                          # our own model file; this is the one type sklearn's tree model needs
                                          skops_trusted_types=["sklearn.ensemble._hist_gradient_boosting.predictor.TreePredictor"])
        version = info_m.registered_model_version
        MlflowClient().set_registered_model_alias(MODEL_NAME, "challenger", version)
    return run.info.run_id, version, table


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(WORK / "sales.csv"), help="sales csv to train on (default work/sales.csv)")
    ap.add_argument("--val-weeks", type=int, default=None, help=f"validation block size (default {T.VAL_WEEKS}); smaller after a drift")
    ap.add_argument("--test-weeks", type=int, default=None, help=f"test block size (default {T.TEST_WEEKS}); smaller after a drift")
    ap.add_argument("--train-weeks", type=int, default=None, help="ROLLING WINDOW: train only on the newest N weeks before the validation "
                                                                    "block (default: all history)")
    ap.add_argument("--golden", default=None, help="golden version to HOLD OUT: train only on weeks before it starts (use with a golden "
                                                     "built by `promotion.golden --from-data`)")
    a = ap.parse_args()
    csv = Path(a.data).resolve()
    WORK.mkdir(exist_ok=True)
    if not csv.exists() and csv == WORK / "sales.csv":
        make_sales().to_csv(csv, index=False)
    if not csv.exists():
        raise SystemExit(f"data file not found: {csv}")
    sales = pd.read_csv(csv)
    if a.golden:
        first = golden_meta(a.golden)["weeks"][0]
        sales = sales[sales.week < first]
        if sales.empty:
            raise SystemExit(f"nothing left to train on before golden {a.golden} starts (week {first})")
        print(f"holding out golden {a.golden} (from week {first}): training on weeks {int(sales.week.min())}-{int(sales.week.max())}")
    run_id, version, table = track_run(sales, sha256(csv), data_file=csv.name, val_weeks=a.val_weeks, test_weeks=a.test_weeks,
                                       golden_version=a.golden, train_weeks=a.train_weeks)
    print(table.round(2).to_string(index=False))
    print(f"\nrun {run_id} | registered {MODEL_NAME} v{version} -> alias 'challenger'")


if __name__ == "__main__":
    main()
