"""Triage verdicts on planted situations. Run: python -m monitoring.test_triage"""
import numpy as np
import pandas as pd

from ingestion.data_gen import make_sales
from monitoring.triage import diagnose

sales = make_sales()
weeks = [119, 120]
FLAGGED = sales[sales.week.isin(weeks)]
SHIFT = [{"type": "prior", "level": "DRIFT", "evidence": "rel_units PSI 1.10"}]


def preds_for(df, factor=1.0, local=None):
    """A forecast that is off by `factor` everywhere, plus an extra miss on the `local` stores."""
    p = df[["store_id", "product_id", "week", "units"]].copy()
    p["pred"] = p.units * factor
    if local is not None:
        p.loc[p.store_id.isin(local), "pred"] = p.units * 3
    return p.drop(columns="units")


def case(name, got, want):
    ok = got["verdict"] == want
    print("PASS" if ok else "FAIL", name, "->", got["verdict"], "| proceed" if got["proceed_to_retrain"] else "| hold")
    assert ok, f"{name}: wanted {want}, got {got['verdict']}"


# broad error + a drift type + clean data = real change
case("broad error, clean data, drift named", diagnose(sales, preds_for(FLAGGED, 1.4), weeks, SHIFT), "REAL_SHIFT")
case("same but no drift type found", diagnose(sales, preds_for(FLAGGED, 1.4), weeks, []), "UNEXPLAINED")

# a data bug in the flagged weeks
bad = sales.copy(); bad.loc[bad[bad.week == 120].index[:5], "units"] = -3
case("negative units in a flagged week", diagnose(bad, preds_for(FLAGGED, 1.4), weeks, SHIFT), "DATA_ISSUE")
dup = pd.concat([sales, FLAGGED.head(10)])
case("duplicate rows", diagnose(dup, preds_for(FLAGGED, 1.4), weeks, SHIFT), "DATA_ISSUE")
thin = sales[~((sales.week == 120) & (sales.store_id <= 3))]            # three stores missing from the last week
case("stores missing from the last week", diagnose(thin, preds_for(FLAGGED, 1.4), weeks, SHIFT), "DATA_ISSUE")

# error in just a few stores
few = sorted(sales.store_id.unique())[:2]
case("error only in 2 stores", diagnose(sales, preds_for(FLAGGED, 1.0, local=few), weeks, SHIFT), "LOCALIZED")
rep = diagnose(sales, preds_for(FLAGGED, 1.0, local=few), weeks, SHIFT)
assert set(rep["checks"][1]["detail"].split("(")[1].strip("[])").split(", ")) >= {str(s) for s in few}, "the report names the stores"
print("PASS the report names the stores")

# data problems win over everything else
case("data issue is reported before a local problem", diagnose(bad, preds_for(FLAGGED, 1.0, local=few), weeks, SHIFT), "DATA_ISSUE")
print("all triage tests passed")
