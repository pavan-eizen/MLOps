"""Step 1.2 - turn raw sales into model inputs (features) that use ONLY THE PAST.

For each row (store, product, week) we predict `units` of that week, using:
    lags          : units 1, 2, 4 and 52 weeks ago (per store-product)
    rolling means : average units over the last 4 and 13 weeks, SHIFTED by one week
                    so the current week is never included
    calendar      : week of year
    known future  : this week's planned promo_flag and price (known in advance by the business)
    ids           : store_id, product_id
Target: units (this week)

BIGGEST TRAP - data leakage: every feature must come from weeks BEFORE the predicted week.
"""
import numpy as np
import pandas as pd

FEATURES = ["store_id", "product_id", "lag_1", "lag_2", "lag_4", "lag_52", "roll_4", "roll_13",
            "week_of_year", "promo_flag", "price"]
TARGET = "units"
KEYS = ["store_id", "product_id"]


def build_features(sales: pd.DataFrame) -> pd.DataFrame:
    """Return `sales` plus feature columns. The first 52 weeks have no lag_52 (NaN) and are dropped by the caller."""
    df = sales.sort_values(KEYS + ["week"]).reset_index(drop=True).copy()
    g = df.groupby(KEYS)["units"]
    for k in (1, 2, 4, 52):
        df[f"lag_{k}"] = g.shift(k)
    for w in (4, 13):
        # shift(1) FIRST, then roll: the window covers weeks t-w ... t-1, never week t
        df[f"roll_{w}"] = g.transform(lambda s, w=w: s.shift(1).rolling(w).mean())
    df["week_of_year"] = df["week"] % 52
    return df


def check_no_leakage(sales: pd.DataFrame, feats: pd.DataFrame) -> None:
    """(1) recompute one row's features by hand from earlier weeks; (2) changing that row's own units must
    not change any of its features. Raises AssertionError if either fails."""
    s, p, wk = 3, 5, 70
    hist = sales[(sales.store_id == s) & (sales.product_id == p)].set_index("week")["units"]
    row = feats[(feats.store_id == s) & (feats.product_id == p) & (feats.week == wk)].iloc[0]
    assert row["lag_1"] == hist[wk - 1] and row["lag_52"] == hist[wk - 52], "lag uses the wrong week"
    assert np.isclose(row["roll_4"], hist.loc[wk - 4:wk - 1].mean()), "roll_4 window is wrong"
    assert np.isclose(row["roll_13"], hist.loc[wk - 13:wk - 1].mean()), "roll_13 window is wrong"

    tampered = sales.copy()
    tampered.loc[(tampered.store_id == s) & (tampered.product_id == p) & (tampered.week == wk), "units"] += 10_000
    row2 = build_features(tampered).query("store_id == @s and product_id == @p and week == @wk").iloc[0]
    for f in ("lag_1", "lag_2", "lag_4", "lag_52", "roll_4", "roll_13"):
        assert row[f] == row2[f] or (np.isnan(row[f]) and np.isnan(row2[f])), f"{f} depends on the row's own units (LEAK)"
    print("no-leakage check passed (hand-recomputed features match; own-week change has no effect)")
