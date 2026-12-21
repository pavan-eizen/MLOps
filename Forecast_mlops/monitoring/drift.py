"""DRIFT detection: has the data we are about to forecast (or just forecast) moved away from the data we know?

    python -m monitoring.drift --new work/new_drop.csv        a new drop WITH actual units (after the week)
    python -m monitoring.drift --plan work/plan_week_N.csv    a plan, BEFORE the week (only price and promo are known)

THE THREE TYPES OF DRIFT (x = inputs, y = what we forecast, here units sold)
    covariate drift   P(x) changed   the INPUTS moved: planned price (price_ratio = price / the product's usual non-promo price),
                                     promotion share (promo_flag) and how DEEP the promotions are (price ratio within promo rows).
                                     Known BEFORE the week.
    prior drift       P(y) changed   the TARGET moved: units sold, relative to the store-product's usual level and adjusted for the
                                     week of the year (rel_units). Needs the actual sales.
    concept drift     P(y|x) changed the RELATIONSHIP moved: the same inputs now give different sales (a promotion lifts less, shoppers
                                     react more to price). Measured as drift of rel_units WITHIN promo rows and WITHIN regular rows over
                                     the last CONCEPT_WINDOW weeks; only trusted when the inputs and the overall level look stable
                                     (otherwise it is "inconclusive": a shift in x or y moves the conditional distribution too).
    plus prediction drift: the forecast total compared with the recent weekly total (forecast_vs_recent).
The accuracy rules in monitor.py are the slowest signal and cannot tell you which type it is.

How it is measured: PSI (population stability index) of the current values against a reference window (default: the last 52
weeks of history), using 10 bins fixed on the reference. A KS statistic is shown as a second opinion.
    PSI < 0.10 stable | 0.10 - 0.25 WATCH | > 0.25 DRIFT
Persistence: for a multi-week drop, a feature only counts as WATCH/DRIFT when it is so in each of the last PERSIST weeks, so one
odd week (a holiday spike) does not raise an alarm - the same idea as monitor.py.

Limits: concept drift is only visible where the data has contrast: promo vs regular rows. A change in price sensitivity among
regular-price rows is hard to see because prices barely vary there.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

ROOT = Path(__file__).resolve().parents[1]
KEYS = ["store_id", "product_id"]
REFERENCE_WEEKS = 52
N_BINS = 10
PSI_WATCH, PSI_DRIFT = 0.10, 0.25
PERSIST = 2                      # consecutive weeks a feature must be WATCH/DRIFT
FORECAST_VS_RECENT_LIMIT = 0.30  # forecast total more than 30% away from the recent weekly average
CONCEPT_WINDOW = 4               # weeks pooled for the concept check (conditional groups are small: ~60 promo rows a week)
SEG_BINS = 5                     # fewer bins than the marginal check, for the same reason
MIN_SEG_ROWS = 100
MIN_DEPTH_ROWS = 40              # promo rows needed to judge the discount depth
SEGMENTS = {"promo": 1, "regular": 0}
TYPE_OF = {"price_ratio": "covariate", "promo_flag": "covariate", "rel_units": "prior"}
PLAN_FEATURES = ["price_ratio", "promo_flag"]
ALL_FEATURES = PLAN_FEATURES + ["rel_units"]
LEVELS = {"stable": 0, "WATCH": 1, "DRIFT": 2}


def psi(ref_prop: np.ndarray, cur_prop: np.ndarray) -> float:
    r, c = np.clip(ref_prop, 1e-4, None), np.clip(cur_prop, 1e-4, None)
    return float(np.sum((c - r) * np.log(c / r)))


def status(value: float) -> str:
    return "DRIFT" if value > PSI_DRIFT else "WATCH" if value > PSI_WATCH else "stable"


class Reference:
    """What 'normal' looks like, learned from history (usually the last 52 weeks)."""

    def __init__(self, history: pd.DataFrame, weeks: int = REFERENCE_WEEKS):
        h = history[history.week > history.week.max() - weeks]
        self.base_price = h[h.promo_flag == 0].groupby("product_id").price.median()
        self.series_mean = h.groupby(KEYS).units.mean().clip(lower=0.5)       # floor avoids dividing by ~0
        self.weeks = (int(h.week.min()), int(h.week.max()))
        # seasonal profile: how busy each week of the year normally is (needs a full 52-week reference to cover every week)
        usual = h[KEYS].merge(self.series_mean.rename("usual").reset_index(), how="left", on=KEYS)["usual"].to_numpy()
        profile = (h.units.to_numpy() / usual)
        self.season = pd.Series(profile, index=h.week.to_numpy() % 52).groupby(level=0).mean()
        self.season = self.season / self.season.mean()
        values = self.features(h)
        self.cond = {}
        for name, flag in SEGMENTS.items():
            v = values.loc[(h.promo_flag == flag).to_numpy(), "rel_units"].dropna().to_numpy()
            e = np.unique(np.quantile(v, np.linspace(0, 1, SEG_BINS + 1)[1:-1]))
            self.cond[name] = {"values": v, "edges": e, "props": self._seg_props(v, e)}
        pr = values.loc[(h.promo_flag == 1).to_numpy(), "price_ratio"].dropna().to_numpy()
        pe = np.unique(np.quantile(pr, np.linspace(0, 1, SEG_BINS + 1)[1:-1]))
        self.depth = {"values": pr, "edges": pe, "props": self._seg_props(pr, pe)}
        self.values, self.edges, self.props = {}, {}, {}
        for f in values:
            v = values[f].dropna().to_numpy()
            self.values[f] = v
            self.edges[f] = np.array([0.5]) if f == "promo_flag" else np.unique(np.quantile(v, np.linspace(0, 1, N_BINS + 1)[1:-1]))
            self.props[f] = self._props(f, v)

    def features(self, df: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=df.index)
        out["price_ratio"] = df.price / df.product_id.map(self.base_price)
        out["promo_flag"] = df.promo_flag.astype(float)
        if "units" in df.columns and df.units.notna().any():
            usual = df[KEYS].merge(self.series_mean.rename("usual").reset_index(), how="left", on=KEYS)["usual"].to_numpy()
            season = (df.week % 52).map(self.season).fillna(1.0).to_numpy()
            out["rel_units"] = df.units / usual / season                          # NaN for store-products with no history
        return out

    @staticmethod
    def _seg_props(v: np.ndarray, edges: np.ndarray) -> np.ndarray:
        counts = np.bincount(np.digitize(v, edges), minlength=len(edges) + 1)
        return counts / max(counts.sum(), 1)

    def _props(self, f: str, v: np.ndarray) -> np.ndarray:
        counts = np.bincount(np.digitize(v, self.edges[f]), minlength=len(self.edges[f]) + 1)
        return counts / max(counts.sum(), 1)


def compare(ref: Reference, current: pd.DataFrame, features: list[str] | None = None) -> dict:
    """PSI, KS and means of each feature for `current` against the reference. {feature: {...}}"""
    feats = ref.features(current)
    out = {}
    for f in (features or [c for c in ALL_FEATURES if c in feats]):
        if f not in feats:
            continue
        v = feats[f].dropna().to_numpy()
        if len(v) == 0:
            continue
        p = psi(ref.props[f], ref._props(f, v))
        out[f] = {"psi": p, "status": status(p), "ks": float(ks_2samp(ref.values[f], v).statistic),
                  "ref_mean": float(ref.values[f].mean()), "cur_mean": float(v.mean()), "n": len(v),
                  "unmatched": int(feats[f].isna().sum())}
    return out


def compare_concept(ref: Reference, current: pd.DataFrame) -> dict:
    """CONCEPT drift: does rel_units look different WITHIN promo rows / WITHIN regular rows? Pass several weeks pooled
    (CONCEPT_WINDOW). {segment: {psi, status, n}}; a segment with fewer than MIN_SEG_ROWS rows is skipped."""
    feats = ref.features(current)
    out = {}
    for name, flag in SEGMENTS.items():
        v = feats.loc[(current.promo_flag == flag).to_numpy(), "rel_units"].dropna().to_numpy()
        if len(v) < MIN_SEG_ROWS:
            continue
        c = ref.cond[name]
        p = psi(c["props"], Reference._seg_props(v, c["edges"]))
        out[name] = {"psi": p, "status": status(p), "n": len(v)}
    return out


def compare_depth(ref: Reference, current: pd.DataFrame, single_week: bool = False) -> dict:
    """COVARIATE drift hidden inside the promo rows: how DEEP are the promotions (price ratio of promoted rows only)?
    The marginal price check cannot see this, because every promo row sits in its lowest bin (a 15% discount and a 30%
    discount look the same there). {} when there are fewer than MIN_DEPTH_ROWS promo rows.
    Pass several weeks pooled. For ONE week (about 60 promo rows) the PSI is noisy (normal weeks reach ~0.18), so with
    single_week=True only a clear DRIFT (> PSI_DRIFT) is reported and everything below counts as stable."""
    feats = ref.features(current)
    v = feats.loc[(current.promo_flag == 1).to_numpy(), "price_ratio"].dropna().to_numpy()
    if len(v) < MIN_DEPTH_ROWS:
        return {}
    d = ref.depth
    p = psi(d["props"], Reference._seg_props(v, d["edges"]))
    st = ("DRIFT" if p > PSI_DRIFT else "stable") if single_week else status(p)
    return {"psi": p, "status": st, "n": len(v), "ref_mean": float(d["values"].mean()), "cur_mean": float(v.mean())}


def classify(assessed: dict, concept: dict, depth: dict | None = None) -> list[dict]:
    """Name the type(s) of drift. `assessed` = assess(...) of the weekly marginal results, `concept` = compare_concept(...)
    over the last CONCEPT_WINDOW weeks, `depth` = compare_depth(...) of the same weeks. Several types can be present at once.
    [] = no drift."""
    cov = {f: r for f, r in assessed.items() if TYPE_OF.get(f) == "covariate"}
    prior = assessed.get("rel_units")
    conc = {s: r for s, r in concept.items() if r["status"] != "stable"}
    deep = depth if depth and depth.get("status", "stable") != "stable" else None
    out = []
    if cov or deep:
        levels = [r["level"] for r in cov.values()] + ([deep["status"]] if deep else [])
        ev = [f"{f} PSI {r['psi']:.2f}" for f, r in cov.items()]
        if deep:
            means = f" (usual {deep['ref_mean']:.2f}, now {deep['cur_mean']:.2f})" if "ref_mean" in deep else ""
            ev.append(f"promo price depth PSI {deep['psi']:.2f}{means}")
        out.append({"type": "covariate", "level": "DRIFT" if "DRIFT" in levels else "WATCH", "evidence": ", ".join(ev),
                    "meaning": "the inputs changed: planned prices and/or the share of promotions are unlike the past",
                    "action": "confirm the plan is intended; forecast with care; retrain only if accuracy also drops"})
    if prior:
        out.append({"type": "prior", "level": prior["level"], "evidence": f"rel_units PSI {prior['psi']:.2f}",
                    "meaning": "units sold moved to a new overall level, beyond the usual season",
                    "action": "if accuracy also fell, retrain on the recent weeks (after a few weeks of new data)"})
    if conc:
        ev = ", ".join(f"{s} rows PSI {r['psi']:.2f}" for s, r in conc.items())
        lvl = "DRIFT" if any(r["status"] == "DRIFT" for r in conc.values()) else "WATCH"
        if cov or deep or prior:
            out.append({"type": "concept_inconclusive", "level": lvl, "evidence": ev,
                        "meaning": "sales look different within promo/regular rows too, but that is expected when the inputs or the overall level moved",
                        "action": "cannot tell whether the relationship changed as well; re-check once the inputs are back to normal"})
        else:
            out.append({"type": "concept", "level": lvl, "evidence": ev,
                        "meaning": "same inputs and same overall level, but sales react differently to them (e.g. a promotion lifts more or less)",
                        "action": "retrain: only new data can teach the new relationship"})
    return out


def weekly(ref: Reference, drop: pd.DataFrame) -> list[dict]:
    return [{"week": int(w), **{f: r for f, r in compare(ref, g).items()}} for w, g in drop.groupby("week")]


def assess(weeks: list[dict]) -> dict:
    """Features that are in trouble NOW: WATCH/DRIFT in each of the last PERSIST weeks.
    {feature: {"level", "since_week", "started_week", "psi"}}
      level        the weaker of the last PERSIST weekly levels = the CURRENT state (not the level at the first alarm)
      started_week first week of the unbroken run of non-stable weeks that ends now = when it became detectable
      since_week   the week that run was first CONFIRMED (PERSIST weeks in a row)
      psi          mean PSI of the last PERSIST weeks
    A drift that has gone back to normal is no longer listed."""
    out = {}
    feats = {f for w in weeks for f in w if f != "week"}
    for f in feats:
        series = sorted(((w["week"], w[f]["status"], w[f]["psi"]) for w in weeks if f in w))
        if len(series) < PERSIST:
            continue
        last = series[-PERSIST:]
        level = min(LEVELS[s] for _, s, _ in last)
        if level < 1:
            continue
        i = len(series) - 1
        while i >= 0 and LEVELS[series[i][1]] >= 1:
            i -= 1
        start = i + 1
        out[f] = {"level": "DRIFT" if level == 2 else "WATCH", "since_week": series[start + PERSIST - 1][0],
                  "started_week": series[start][0], "psi": float(np.mean([p for _, _, p in last]))}
    return out


def check_plan(history: pd.DataFrame, plan: pd.DataFrame, ref: Reference | None = None) -> dict:
    """BEFORE the week: is the planned price / promotion unusual? One week only, so no persistence."""
    ref = ref or Reference(history)
    res = {f: r for f, r in compare(ref, plan.assign(units=np.nan), PLAN_FEATURES).items() if f in PLAN_FEATURES}
    depth = compare_depth(ref, plan, single_week=True)
    if depth:
        res["promo_depth"] = depth                       # how deep the planned promotions are
    return res


def forecast_vs_recent(forecast_total: float, history: pd.DataFrame, weeks: int = 4) -> dict:
    recent = history[history.week > history.week.max() - weeks].groupby("week").units.sum().mean()
    ratio = forecast_total / recent
    return {"forecast_total": float(forecast_total), "recent_weekly_avg": float(recent), "ratio": float(ratio),
            "status": "WATCH" if abs(ratio - 1) > FORECAST_VS_RECENT_LIMIT else "stable"}


def describe_plan_check(res: dict) -> list[str]:
    return [f"{f}: PSI {r['psi']:.3f} ({r['status']}) | usual mean {r['ref_mean']:.3f}, planned {r['cur_mean']:.3f}" for f, r in res.items()]


def main() -> int:
    ap = argparse.ArgumentParser()
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument("--new", help="csv of a new drop with actual units")
    g.add_argument("--plan", help="csv plan: store_id, product_id, promo_flag, price")
    ap.add_argument("--data", default=str(ROOT / "work" / "sales.csv"), help="trusted history")
    a = ap.parse_args()
    history = pd.read_csv(a.data)
    ref = Reference(history)
    print(f"reference: weeks {ref.weeks[0]}-{ref.weeks[1]} of {a.data}\n")
    if a.plan:
        for line in describe_plan_check(check_plan(history, pd.read_csv(a.plan), ref)):
            print(" ", line)
        return 0
    drop = pd.read_csv(a.new)
    wk = weekly(ref, drop)
    print("weekly PSI              COVARIATE P(x)                PRIOR P(y)")
    print("week  " + "  ".join(f"{f:>16s}" for f in ALL_FEATURES))
    for w in wk:
        print(f"{w['week']:>4}  " + "  ".join(f"{w[f]['psi']:>9.3f} {w[f]['status']:>6s}" if f in w else f"{'-':>16s}" for f in ALL_FEATURES))
    res = assess(wk)
    last = drop[drop.week > drop.week.max() - CONCEPT_WINDOW]
    concept = compare_concept(ref, last)
    print(f"\nCONCEPT P(y|x), last {CONCEPT_WINDOW} weeks (weeks {int(last.week.min())}-{int(last.week.max())}), units within each kind of row:")
    for s, r in concept.items():
        print(f"  {s:8s} rows (n={r['n']}): PSI {r['psi']:.3f} ({r['status']})")
    depth = compare_depth(ref, last)
    if depth:
        print(f"COVARIATE, how deep the promotions are (promo rows only, n={depth['n']}): PSI {depth['psi']:.3f} ({depth['status']}) | "
              f"usual price ratio {depth['ref_mean']:.2f}, now {depth['cur_mean']:.2f}")
    found = classify(res, concept, depth)
    print("\nDIAGNOSIS:" + ("" if found else " no drift"))
    for d in found:
        print(f"  [{d['level']}] {d['type'].replace('_', ' ')} drift - {d['evidence']}\n      meaning: {d['meaning']}\n      action : {d['action']}")
    return 2 if any(r["level"] == "DRIFT" for r in res.values()) else 0


if __name__ == "__main__":
    sys.exit(main())
