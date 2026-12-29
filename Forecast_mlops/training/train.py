"""Step 1.4 - train and evaluate a gradient-boosted trees model.

Model: scikit-learn HistGradientBoostingRegressor (same family as LightGBM; LightGBM needs the macOS library
libomp, which is not installed here - swap it back in later if you install libomp).

Split BY TIME, never randomly, RELATIVE TO THE LATEST WEEK in the data:
    test = last 10 weeks, validation = the 10 weeks before that, train = everything earlier.
    With 120 weeks of data this is train <=100, validation 101-110, test 111-120 (as before);
    when new weeks are added, the split moves forward and the model really learns from them.
Baselines to beat:  "same as last week" (lag_1) and "same as 52 weeks ago" (lag_52).
If LightGBM can't clearly beat both on the test weeks, the model is not worth deploying.
"""
import numpy as np
import pandas as pd
import argparse
from pathlib import Path
from sklearn.ensemble import HistGradientBoostingRegressor

from common import metrics as M
from ingestion.data_gen import make_sales
from features.features import FEATURES, TARGET, build_features, check_no_leakage

VAL_WEEKS, TEST_WEEKS = 10, 10    # size of the validation and test blocks, counted back from the latest week


def split_weeks(df: pd.DataFrame, val_weeks: int | None = None, test_weeks: int | None = None) -> tuple[int, int]:
    """(train_end, val_end) week numbers for this data: the split follows the latest week.
    Block sizes default to VAL_WEEKS / TEST_WEEKS. After a drift, use SMALLER blocks so the model can train on the newest
    weeks (anything in the validation/test blocks is never trained on); the golden set is then the real exam."""
    v = VAL_WEEKS if val_weeks is None else val_weeks
    t = TEST_WEEKS if test_weeks is None else test_weeks
    if v < 1 or t < 1:
        raise ValueError("validation and test blocks need at least 1 week each")
    val_end = int(df.week.max()) - t
    return val_end - v, val_end


def split_by_time(df: pd.DataFrame, val_weeks: int | None = None, test_weeks: int | None = None, train_weeks: int | None = None):
    """train_weeks = ROLLING WINDOW: train only on the newest `train_weeks` weeks before the validation block (None = all history).
    The lag features are already computed from the full history, so a window does not lose lag_52 / roll_13."""
    train_end, val_end = split_weeks(df, val_weeks, test_weeks)
    if train_weeks is not None and train_weeks < 1:
        raise ValueError("train_weeks must be at least 1")
    train = df[df.week <= train_end]
    if train_weeks is not None:
        train = train[train.week > train_end - train_weeks]
    val = df[(df.week > train_end) & (df.week <= val_end)]
    test = df[df.week > val_end]
    return train, val, test


PARAMS = dict(max_iter=300, learning_rate=0.05, loss="poisson", early_stopping=False, random_state=42)


def fit_and_evaluate(sales: pd.DataFrame, params: dict | None = None, val_weeks: int | None = None, test_weeks: int | None = None,
                     train_weeks: int | None = None):
    """Train on the early weeks, pick tree count on the validation block, score the last test block (see split_weeks).
    Returns (model, best_iter, test_with_predictions, results_table, by_store_wmape, info)."""
    feats = build_features(sales)
    check_no_leakage(sales, feats)
    data = feats.dropna(subset=FEATURES)
    train, val, test = split_by_time(data, val_weeks, test_weeks, train_weeks)

    model = HistGradientBoostingRegressor(**(params or PARAMS))
    model.fit(train[FEATURES], train[TARGET])
    # choose the number of trees on the VALIDATION weeks (time-ordered), then predict the test weeks with that many
    val_wmape = [M.wmape(val[TARGET], p) for p in model.staged_predict(val[FEATURES])]
    best_iter = int(np.argmin(val_wmape)) + 1
    for i, p in enumerate(model.staged_predict(test[FEATURES]), start=1):
        if i == best_iter:
            test = test.assign(pred=np.clip(p, 0, None))
            break

    rows = []
    for name, col in [("same as last week", "lag_1"), ("same as 52 wks ago", "lag_52"), ("Boosted trees", "pred")]:
        rows.append({"model": name, "WMAPE %": M.wmape(test[TARGET], test[col]), "bias %": M.bias(test[TARGET], test[col])})
    by_store = M.wmape_by_group(test, "store_id")
    train_end, val_end = split_weeks(data, val_weeks, test_weeks)
    info = {"rows_train": len(train), "rows_val": len(val), "rows_test": len(test), "val_wmape": min(val_wmape),
            "train_start": int(train.week.min()), "train_end": train_end, "val_end": val_end, "last_week": int(data.week.max()),
            "train_weeks": train_weeks or 0, "val_weeks": val_end - train_end, "test_weeks": int(data.week.max()) - val_end}
    return model, best_iter, test, pd.DataFrame(rows), by_store, info


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(Path(__file__).resolve().parents[1] / "work" / "sales.csv"))
    a = ap.parse_args()
    sales = pd.read_csv(a.data)
    model, best_iter, test, table, by_store, info = fit_and_evaluate(sales)
    print(f"rows  train {info['rows_train']:,} | val {info['rows_val']:,} | test {info['rows_test']:,}\n")
    print(table.round(2).to_string(index=False))
    print(f"\nbest number of trees on validation: {best_iter}")
    print(f"Boosted-trees WMAPE by store: min {by_store.min():.1f}% | median {by_store.median():.1f}% | max {by_store.max():.1f}%")


if __name__ == "__main__":
    main()
