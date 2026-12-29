"""Side-by-side comparison of candidate models against the current champion. Nothing is registered or promoted.

    python -m training.compare_models                 (data work/sales.csv, latest golden set)
    python -m training.compare_models --no-log        (print only, write nothing to MLflow)

Fair test: every candidate sees the SAME features, the SAME time split (train / validation / test block, see
training.train.split_weeks) and the SAME frozen golden set as the champion. For every candidate it reports
    test   : the last 10 weeks of the data  (the champion never trained on these either)
    golden : the frozen exam                (what the promotion gate uses)
and whether the candidate WOULD pass the promotion gate against the champion. Passing here promotes nothing.
If a candidate looks better, put it through the real flow: train_tracked -> gate.

Every candidate is logged as a run in the MLflow experiment `model_comparison` (separate from `weekly_forecast`).
"""
import argparse
import hashlib
import json
import sys
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import metrics as M
from features.features import FEATURES, TARGET, build_features
from promotion import gate
from promotion.golden import golden_meta, latest_version, load_golden
from training import train as T

ROOT = Path(__file__).resolve().parents[1]
EXPERIMENT = "model_comparison"
HGB_DEEPER = dict(T.PARAMS, learning_rate=0.03, max_iter=800, max_leaf_nodes=63, min_samples_leaf=40)


def fit_hgb(params: dict, train: pd.DataFrame, val: pd.DataFrame):
    """Boosted trees: pick the tree count on validation, then REFIT with exactly that many trees so the model we keep
    is the model we evaluated."""
    probe = HistGradientBoostingRegressor(**params).fit(train[FEATURES], train[TARGET])
    best = int(np.argmin([M.wmape(val[TARGET], p) for p in probe.staged_predict(val[FEATURES])])) + 1
    model = HistGradientBoostingRegressor(**{**params, "max_iter": best}).fit(train[FEATURES], train[TARGET])
    return model, {"trees": best}


def fit_forest(train: pd.DataFrame, val: pd.DataFrame):
    m = RandomForestRegressor(n_estimators=200, min_samples_leaf=5, n_jobs=-1, random_state=42)
    return m.fit(train[FEATURES], train[TARGET]), {"trees": 200}


def fit_glm(train: pd.DataFrame, val: pd.DataFrame):
    m = make_pipeline(StandardScaler(), PoissonRegressor(alpha=1e-3, max_iter=500))
    return m.fit(train[FEATURES], train[TARGET]), {}


CANDIDATES = {
    "hgb_poisson_refit": lambda tr, va: fit_hgb(T.PARAMS, tr, va),          # same settings as the champion, evaluated as deployed
    "hgb_deeper": lambda tr, va: fit_hgb(HGB_DEEPER, tr, va),
    "random_forest": fit_forest,
    "poisson_glm_linear": fit_glm,
}


def load_champion(tracking_uri: str):
    mlflow.set_tracking_uri(tracking_uri)
    try:
        v = MlflowClient().get_model_version_by_alias(gate.MODEL_NAME, "champion").version
    except Exception:
        raise SystemExit("no champion to compare against")
    return mlflow.pyfunc.load_model(f"models:/{gate.MODEL_NAME}/{v}"), v


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "work" / "sales.csv"))
    ap.add_argument("--golden", default=None)
    ap.add_argument("--tracking-uri", default=f"sqlite:///{ROOT / 'work' / 'mlflow.db'}")
    ap.add_argument("--no-log", action="store_true", help="print only; write nothing to MLflow")
    a = ap.parse_args()

    data_path = Path(a.data).resolve()
    if not data_path.exists():
        raise SystemExit(f"data file not found: {data_path}; run `make data` first")
    data_sha = hashlib.sha256(data_path.read_bytes()).hexdigest()
    sales = pd.read_csv(data_path)
    dataset = {
        "path": str(data_path),
        "sha256": data_sha,
        "version": f"sha256:{data_sha[:16]}",
        "rows": int(len(sales)),
        "stores": int(sales.store_id.nunique()),
        "products": int(sales.product_id.nunique()),
        "first_week": int(sales.week.min()),
        "last_week": int(sales.week.max()),
    }
    version = a.golden or latest_version()
    golden_info = golden_meta(version)
    golden_start = int(golden_info["weeks"][0])
    # Never let a real-data golden block leak into candidate training or the
    # time-based test split. Synthetic golden sets are unchanged by this rule.
    training_sales = sales[sales.week < golden_start]
    gold = load_golden(version, training_sales=training_sales)
    data = build_features(training_sales).dropna(subset=FEATURES)
    train, val, test = T.split_by_time(data)
    train_end, val_end = T.split_weeks(data)
    print(f"data weeks {int(data.week.min())}-{int(data.week.max())} | train <= {train_end} | validation <= {val_end} | "
          f"test {val_end + 1}-{int(data.week.max())} | golden {version} weeks {golden_info['weeks']}\n")

    champ_model, champ_v = load_champion(a.tracking_uri)
    champ_g = gate.score(champ_model, gold)
    champ_t = gate.score(champ_model, test)
    rows = [{"model": f"champion v{champ_v}", "test WMAPE": champ_t["wmape"], "test bias": champ_t["bias"],
             "golden WMAPE": champ_g["wmape"], "golden bias": champ_g["bias"], "worst store vs champ": 0.0, "gate would": "-"}]
    runs = []
    for name, fit in CANDIDATES.items():
        model, info = fit(train, val)
        g, t = gate.score(model, gold), gate.score(model, test)
        passed, checks = gate.decide(g, champ_g)
        worst = max(g["by_store"][s] - champ_g["by_store"][s] for s in champ_g["by_store"])
        rows.append({"model": name, "test WMAPE": t["wmape"], "test bias": t["bias"], "golden WMAPE": g["wmape"],
                     "golden bias": g["bias"], "worst store vs champ": worst, "gate would": "PASS" if passed else "FAIL"})
        runs.append((name, model, info, t, g, passed))

    table = pd.DataFrame(rows)
    print(table.round(2).to_string(index=False))
    base = champ_g["baseline_best"]
    print(f"\nbest simple baseline on golden: {base:.2f}% WMAPE | lower WMAPE is better | 'worst store vs champ' = biggest store-level WMAPE loss in points")
    best = table.iloc[1:].sort_values("golden WMAPE").iloc[0]
    delta = best["golden WMAPE"] - champ_g["wmape"]
    print(f"best candidate on golden: {best['model']} ({delta:+.2f} pts vs champion)")

    if not a.no_log:
        mlflow.set_tracking_uri(a.tracking_uri)
        mlflow.set_experiment(EXPERIMENT)
        for name, model, info, t, g, passed in runs:
            with mlflow.start_run(run_name=name):
                mlflow.log_params({"model": name, **info, "train_end_week": train_end, "val_end_week": val_end,
                                   "golden": version, "dataset_rows": dataset["rows"],
                                   "dataset_stores": dataset["stores"], "dataset_products": dataset["products"]})
                mlflow.log_metrics({"test_wmape": t["wmape"], "test_bias": t["bias"], "golden_wmape": g["wmape"],
                                    "golden_bias": g["bias"], "champion_golden_wmape": champ_g["wmape"]})
                mlflow.set_tags({"champion_version": str(champ_v), "gate_would_pass": str(passed), "registered": "no",
                                 "dataset_version": dataset["version"], "dataset_sha256": data_sha,
                                 "dataset_file": data_path.name})
                mlflow.log_text(json.dumps(dataset, indent=2), "dataset_manifest.json")
                mlflow.log_text(table.to_csv(index=False), "comparison.csv")
                mlflow.sklearn.log_model(model, name="candidate_model")
        print(f"\nlogged {len(runs)} runs to MLflow experiment '{EXPERIMENT}' (nothing registered, champion unchanged)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
