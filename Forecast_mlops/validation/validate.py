"""Stage 2 - validate a weekly sales drop BEFORE it is used for training.

Usage:  python -m validation.validate NEW.csv [--history work/sales.csv] [--report work/validation_report.json]
Exit code 0 = ok (warnings allowed), 1 = at least one HARD failure (pipeline must stop).

HARD  = data is broken, training is blocked.
WARN  = looks unusual, logged, a person decides.
`history` is the data we already trust; it is the yardstick for the warnings.
"""
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

COLS = ["store_id", "product_id", "week", "units", "price", "promo_flag"]
KEYS = ["store_id", "product_id"]
CHANGE_LIMIT = 0.20      # warn when a mean moves more than 20% vs history (30% missed a -30% demand drop and a +25% price rise)
PROMO_USUAL = 0.10       # usual share of promo rows
PROMO_TOL = 0.05         # warn when more than 5 points away


def validate(new: pd.DataFrame, history: pd.DataFrame | None = None) -> dict:
    hard, warn = [], []

    def H(code, msg): hard.append({"check": code, "detail": msg})
    def W(code, msg): warn.append({"check": code, "detail": msg})

    # 1) columns and types - nothing else can run without these
    missing = [c for c in COLS if c not in new.columns]
    if missing:
        H("columns_missing", f"missing columns: {missing}")
        return {"ok": False, "rows": len(new), "hard_failures": hard, "warnings": warn}
    bad_type = [c for c in COLS if not pd.api.types.is_numeric_dtype(new[c])]
    if bad_type:
        H("not_numeric", f"non-numeric columns: {bad_type}")
        return {"ok": False, "rows": len(new), "hard_failures": hard, "warnings": warn}

    # 2) nulls
    nulls = new[COLS].isna().sum()
    if nulls.any():
        H("nulls", {c: int(n) for c, n in nulls.items() if n})

    # 3) duplicate keys
    dup = int(new.duplicated(KEYS + ["week"]).sum())
    if dup:
        H("duplicate_rows", f"{dup} duplicate (store, product, week) rows")

    # 4) value ranges
    if (new.units < 0).any():
        H("negative_units", f"{int((new.units < 0).sum())} rows with units < 0")
    if (new.units % 1 != 0).any():
        H("fractional_units", "units must be whole numbers")
    if (new.price <= 0).any():
        H("bad_price", f"{int((new.price <= 0).sum())} rows with price <= 0")
    if (~new.promo_flag.isin([0, 1])).any():
        H("bad_promo_flag", "promo_flag must be 0 or 1")

    # 5) gaps: every store-product series must have every week from its first to its last
    span = new.groupby(KEYS)["week"].agg(["min", "max", "nunique"])
    gaps = span[(span["max"] - span["min"] + 1) != span["nunique"]]
    if len(gaps):
        H("missing_weeks", f"{len(gaps)} store-product series have gaps (lags would be wrong)")

    # 6) comparisons with history -> warnings only
    if history is not None and len(history):
        new_stores = set(new.store_id) - set(history.store_id)
        new_prods = set(new.product_id) - set(history.product_id)
        if new_stores: W("new_store_ids", f"never seen before: {sorted(new_stores)}")
        if new_prods: W("new_product_ids", f"never seen before: {sorted(new_prods)}")
        for col in ("units", "price"):
            h, n = history[col].mean(), new[col].mean()
            if h and abs(n / h - 1) > CHANGE_LIMIT:
                W(f"{col}_shift", f"mean {col}: history {h:.2f} -> new {n:.2f} ({n / h - 1:+.0%})")
    promo = new.promo_flag.mean()
    if abs(promo - PROMO_USUAL) > PROMO_TOL:
        W("promo_share", f"promo share {promo:.1%} (usual ~{PROMO_USUAL:.0%})")

    return {"ok": not hard, "rows": len(new), "hard_failures": hard, "warnings": warn}


def main() -> int:
    here = Path(__file__).resolve().parents[1] / "work"
    ap = argparse.ArgumentParser()
    ap.add_argument("new_csv")
    ap.add_argument("--history", default=None, help="trusted earlier data (csv) for the warnings")
    ap.add_argument("--report", default=str(here / "validation_report.json"))
    a = ap.parse_args()
    hist = pd.read_csv(a.history) if a.history else None
    rep = validate(pd.read_csv(a.new_csv), hist)
    Path(a.report).write_text(json.dumps(rep, indent=2, default=str))
    print("PASS" if rep["ok"] else "FAIL", f"| rows={rep['rows']} hard={len(rep['hard_failures'])} warnings={len(rep['warnings'])}")
    for x in rep["hard_failures"]: print("  HARD:", x["check"], "-", x["detail"])
    for x in rep["warnings"]: print("  warn:", x["check"], "-", x["detail"])
    return 0 if rep["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
