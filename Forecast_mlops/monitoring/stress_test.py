"""Stress test: how does the champion cope with NEW DATA that behaves differently from its training data?

    python -m monitoring.stress_test

Read-only: it loads the champion from the registry and the history from work/sales.csv and changes neither.
It writes work/stress_test_report.csv and prints two tables.

1. SCENARIOS - 12 new weeks (121-132) generated under different conditions (demand shock, price hike, promo surge, ...).
   The champion forecasts them ONE WEEK AT A TIME, exactly as in production: the features of week w only use actual
   sales of earlier weeks, plus the planned promo and price of week w. For each scenario we report
     - accuracy (WMAPE, bias) and the same-as-last-week baseline on the same weeks
     - what validate.py would say about the new drop (warnings)
     - which TYPE of drift monitoring.drift names: covariate (inputs), prior (units), concept (relationship; '?' = cannot be separated)
     - whether monitor.py's retrain rules would fire, and after how many weeks
2. DATA QUALITY - broken drops (nulls, gaps, duplicates, ...) and what the validator does with them.

The scenario generator mirrors ingestion/data_gen.py (same stores, products and base levels) with knobs for each change.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from common import metrics as M
from features.features import FEATURES, build_features
from inference import predict as P
from ingestion.data_gen import N_PRODUCTS, N_STORES, SEED
from monitoring import drift, monitor
from validation.validate import validate

ROOT = Path(__file__).resolve().parents[1]
WEEKS = range(121, 133)

# what each scenario changes. Defaults = the process the model was trained on.
DEFAULT = dict(demand=1.0, price=1.0, promo_share=0.10, promo_lift=1.4, elasticity=1.2, season_amp=0.2, season_phase=0.0,
               noise=None, stockout=0.0, spike={})
SCENARIOS = {
    "control (same as training)": {},
    "demand +30%": dict(demand=1.3),
    "demand -30%": dict(demand=0.7),
    "price list +25%": dict(price=1.25),
    "promo surge (35% of rows)": dict(promo_share=0.35),
    "promo lift 1.4 -> 2.2": dict(promo_lift=2.2),
    "shoppers more price-sensitive": dict(elasticity=2.2),
    "holiday spike (week 125 x2.5)": dict(spike={125: 2.5}),
    "seasonality shifted 10 weeks": dict(season_phase=10.0, season_amp=0.4),
    "noisy demand (overdispersed)": dict(noise=2.0),
    "stock-outs (6% of rows sell 0)": dict(stockout=0.06),
}


def make_scenario(*, weeks=None, **changes) -> pd.DataFrame:
    """12 weeks (or `weeks`) of sales for the same 20 stores x 30 products, with the given changes (see DEFAULT)."""
    c = {**DEFAULT, **changes}
    base = np.random.default_rng(SEED)                       # same first two draws as data_gen -> same base levels and prices
    level = base.lognormal(2.8, 0.6, N_STORES * N_PRODUCTS).reshape(N_STORES, N_PRODUCTS)
    bprice = base.uniform(2.0, 12.0, N_PRODUCTS)
    rng = np.random.default_rng(1234)
    df = pd.MultiIndex.from_product([range(1, N_STORES + 1), range(1, N_PRODUCTS + 1), WEEKS if weeks is None else weeks],
                                    names=["store_id", "product_id", "week"]).to_frame(index=False)
    lv, bp = level[df.store_id - 1, df.product_id - 1], bprice[df.product_id - 1]
    df["promo_flag"] = (rng.random(len(df)) < c["promo_share"]).astype(int)
    df["price"] = np.round(bp * c["price"] * np.where(df.promo_flag == 1, 0.85, 1.0) * rng.normal(1.0, 0.02, len(df)), 2)
    season = 1 + c["season_amp"] * np.sin(2 * np.pi * (df.week + c["season_phase"]) / 52)
    expected = (lv * c["demand"] * season * np.where(df.promo_flag == 1, c["promo_lift"], 1.0)
                * (df.price / bp) ** -c["elasticity"] * df.week.map(c["spike"]).fillna(1.0))
    if c["noise"]:                                           # gamma-poisson: same mean, fatter tails
        expected = expected * rng.gamma(c["noise"], 1 / c["noise"], len(df))
    df["units"] = rng.poisson(expected)
    if c["stockout"]:
        df.loc[rng.random(len(df)) < c["stockout"], "units"] = 0
    return df[["store_id", "product_id", "week", "units", "price", "promo_flag"]]


def forecast_one_week_ahead(model, history: pd.DataFrame, drop: pd.DataFrame) -> pd.DataFrame:
    """Predict every row of `drop` as in production (features use actuals of earlier weeks only)."""
    feats = build_features(pd.concat([history, drop], ignore_index=True))
    rows = feats[feats.week >= drop.week.min()].dropna(subset=FEATURES)
    return rows.assign(pred=np.clip(model.predict(rows[FEATURES]), 0, None))


def week_by_week(scored: pd.DataFrame) -> list[dict]:
    return [{"week": int(w), "wmape": M.wmape(g.units, g.pred), "bias": M.bias(g.units, g.pred),
             "baseline_wmape": M.wmape(g.units, g.lag_1)} for w, g in scored.groupby("week")]


def first_flag(weeks: list[dict], reference: float):
    for k in range(1, len(weeks) + 1):
        if monitor.decide(weeks[:k], reference)[0] == "retrain":
            return weeks[k - 1]["week"], monitor.decide(weeks[:k], reference)[1]
    return None, []


def broken_drops(good: pd.DataFrame) -> dict:
    """The same drop with one thing broken at a time."""
    def with_(f):
        d = good.copy(); f(d); return d
    return {
        "nulls in units": with_(lambda d: d.__setitem__("units", d.units.mask(d.index % 50 == 0))),
        "a whole week missing": good[good.week != 126],
        "duplicate rows": pd.concat([good, good.head(50)]),
        "negative units": with_(lambda d: d.__setitem__("units", d.units.where(d.index % 97 != 0, -5))),
        "price 0": with_(lambda d: d.__setitem__("price", d.price.where(d.index % 97 != 0, 0.0))),
        "promo_flag = 2": with_(lambda d: d.__setitem__("promo_flag", d.promo_flag.where(d.index % 97 != 0, 2))),
        "units as text": with_(lambda d: d.__setitem__("units", d.units.astype(str))),
        "new store 21 and new product 31": pd.concat([good, good[(good.store_id == 1) & (good.product_id == 1)].assign(store_id=21),
                                                      good[(good.store_id == 1) & (good.product_id == 1)].assign(product_id=31)]),
    }


def main() -> int:
    history = pd.read_csv(ROOT / "work" / "sales.csv")
    model, version = P.load_champion(f"sqlite:///{ROOT / 'work' / 'mlflow.db'}")
    reference = monitor.reference_wmape(version, f"sqlite:///{ROOT / 'work' / 'mlflow.db'}", None)
    dref = drift.Reference(history)
    print(f"champion v{version} | history weeks 1-{int(history.week.max())} | reference (golden) WMAPE {reference:.2f}% | "
          f"scenario weeks {WEEKS[0]}-{WEEKS[-1]}\n")

    rows = []
    for name, changes in SCENARIOS.items():
        drop = make_scenario(**changes)
        scored = forecast_one_week_ahead(model, history, drop)
        weeks = week_by_week(scored)
        w, why = first_flag(weeks, reference)
        warn = sorted(x["check"] for x in validate(drop, history)["warnings"])
        dflags = drift.assess(drift.weekly(dref, drop))
        found = drift.classify(dflags, drift.compare_concept(dref, drop[drop.week > drop.week.max() - drift.CONCEPT_WINDOW]))
        dtxt = ", ".join(f"{x['type'].replace('_inconclusive', '?')}" for x in found) or "-"
        rows.append({"scenario": name, "WMAPE %": M.wmape(scored.units, scored.pred), "bias %": M.bias(scored.units, scored.pred),
                     "last-week baseline %": M.wmape(scored.units, scored.lag_1),
                     "validator warns": ", ".join(warn) or "-", "drift type": dtxt,
                     "retrain flagged": f"week {w} ({w - WEEKS[0] + 1} wks in)" if w else "never",
                     "why": why[0].split(":")[0] if why else "-"})
    report = pd.DataFrame(rows)
    report["vs control (pts)"] = report["WMAPE %"] - report["WMAPE %"].iloc[0]
    report.round(2).to_csv(ROOT / "work" / "stress_test_report.csv", index=False)
    show = report[["scenario", "WMAPE %", "vs control (pts)", "bias %", "last-week baseline %", "retrain flagged", "validator warns", "drift type"]]
    print(show.round(2).to_string(index=False))

    print("\nDATA QUALITY - the control drop with one thing broken:")
    good = make_scenario()
    for name, bad in broken_drops(good).items():
        r = validate(bad, history)
        hard = ", ".join(sorted({x["check"] for x in r["hard_failures"]})) or "-"
        warn = ", ".join(sorted({x["check"] for x in r["warnings"]})) or "-"
        print(f"  {name:34s} {'BLOCKED' if not r['ok'] else 'allowed':8s} hard: {hard:34s} warnings: {warn}")
    print(f"\nreport saved: work/stress_test_report.csv")
    return 0


if __name__ == "__main__":
    sys.exit(main())
