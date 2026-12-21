"""Step 1.3 - the numbers we judge models by.

WMAPE = sum(|actual - predicted|) / sum(actual) * 100   (handles zeros better than plain MAPE)
bias  = sum(predicted - actual) / sum(actual) * 100     (>0 over-forecasting, <0 under-forecasting)
Per-group WMAPE (per store, per product group) is needed later for the promotion gate.
"""
import numpy as np
import pandas as pd


def wmape(actual, predicted) -> float:
    a, p = np.asarray(actual, float), np.asarray(predicted, float)
    total = a.sum()
    return float("nan") if total == 0 else 100.0 * np.abs(a - p).sum() / total


def bias(actual, predicted) -> float:
    a, p = np.asarray(actual, float), np.asarray(predicted, float)
    total = a.sum()
    return float("nan") if total == 0 else 100.0 * (p - a).sum() / total


def wmape_by_group(df: pd.DataFrame, group_col: str, actual_col: str = "units", pred_col: str = "pred") -> pd.Series:
    """WMAPE for each value of `group_col` (e.g. store_id)."""
    return df.groupby(group_col).apply(lambda g: wmape(g[actual_col], g[pred_col]), include_groups=False)
