"""TRIAGE: the step between "the monitor says retrain" and "retrain".

    python -m monitoring.triage --week 126 --data work/hist_actual.csv

A retrain is only worth it when the drop in accuracy is a REAL, BROAD change in the world. So before any retrain we ask:
    1. Is the data of the bad weeks clean?        hard validation failures, or fewer rows than a normal week  -> DATA_ISSUE
    2. Is the error spread over the whole range?  a few stores / products carry most of the error             -> LOCALIZED
    3. Can the drift monitor name a cause?        covariate (inputs), prior (demand level), concept           -> REAL_SHIFT
       (accuracy is bad but nothing in the data explains it)                                                  -> UNEXPLAINED
Only REAL_SHIFT goes on to a retrain. Every other verdict stops the loop and says what to check, because retraining on
bad data, or on a problem in a few stores, would teach the model the wrong thing.

Exit code 0 = REAL_SHIFT (retrain may go ahead), 4 = hold (read the report). The report is saved to work/triage/week_<N>.json
and the verdict is written as a tag on the model's monitoring run.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import pandas as pd

from monitoring import drift, monitor
from validation.validate import KEYS, validate

HERE = Path(__file__).resolve().parents[1]
TOP_SHARE = 0.20          # the top 20% of stores (or products) ...
CONCENTRATED = 0.40       # ... carrying more than 40% of the absolute error = the problem is local (global drops: ~25%; 3 bad stores of 20: ~45%)
MIN_ROWS = 0.95           # a bad week should have at least 95% of the rows of a normal week
PROCEED = {"REAL_SHIFT"}


def concentration(j: pd.DataFrame, col: str) -> tuple[float, list]:
    """Share of the total absolute error carried by the top 20% of `col` values, and those values."""
    err = (j.pred - j.units).abs().groupby(j[col]).sum().sort_values(ascending=False)
    k = max(1, round(len(err) * TOP_SHARE))
    total = err.sum()
    return (float(err.head(k).sum() / total) if total else 0.0), [int(x) for x in err.head(k).index]


def diagnose(sales: pd.DataFrame, preds: pd.DataFrame, weeks: list[int], drift_types: list[dict]) -> dict:
    """Pure function. sales = actuals incl. the flagged weeks, preds = the saved forecasts of those weeks (store_id, product_id,
    week, pred), weeks = the weeks the monitor flagged, drift_types = drift.classify(...) output. Returns the verdict + evidence."""
    first = min(weeks)
    new, history = sales[sales.week.isin(weeks)], sales[sales.week < first]
    checks, verdict, todo = [], None, []

    # 1) is the data clean?
    rep = validate(new, history)
    normal = history[history.week >= first - 4].groupby("week").size().median() if len(history) else len(new) / len(weeks)
    thin = [w for w in weeks if (new.week == w).sum() < MIN_ROWS * normal]
    bad = [f"{h['check']}: {h['detail']}" for h in rep["hard_failures"]] + [f"week {w}: only {(new.week == w).sum()} rows (normal ~{normal:.0f})" for w in thin]
    checks.append({"check": "data is clean", "ok": not bad, "detail": bad or "no hard validation failures, row counts normal"})
    if bad:
        verdict, todo = "DATA_ISSUE", ["fix the data source and re-run; do NOT retrain on these weeks"]

    # 2) is the error everywhere, or in a few stores / products?
    j = preds.merge(new[[*KEYS, "week", "units"]], on=[*KEYS, "week"])
    spread = {}
    for col in ("store_id", "product_id"):
        share, top = concentration(j, col)
        spread[col] = {"share": round(share, 3), "top": top}
        checks.append({"check": f"error spread over {col}", "ok": share <= CONCENTRATED,
                       "detail": f"the top {TOP_SHARE:.0%} of {col}s carry {share:.0%} of the error" + (f" ({top[:8]})" if share > CONCENTRATED else "")})
    local = [c for c, v in spread.items() if v["share"] > CONCENTRATED]
    if verdict is None and local:
        verdict = "LOCALIZED"
        todo = [f"look at {c}s {spread[c]['top'][:8]} (promo, stock-out, store event, feed problem); a global retrain will not fix a local issue" for c in local]

    # 3) can the drift monitor name a cause?
    names = sorted({d["type"] for d in drift_types})
    checks.append({"check": "drift monitor names a cause", "ok": bool(names), "detail": names or "no drift type found in the inputs or the target"})
    if verdict is None and names:
        verdict = "REAL_SHIFT"
        todo = ["the data is clean and the error is broad: a real change. Retrain (after enough post-change weeks, see the window option)"]
    if verdict is None:
        verdict, todo = "UNEXPLAINED", ["accuracy is bad but the data is clean and no drift type explains it: a person must investigate before any retrain"]

    return {"verdict": verdict, "proceed_to_retrain": verdict in PROCEED, "weeks": weeks, "checks": checks,
            "drift_types": [{"type": d["type"], "level": d["level"], "evidence": d["evidence"]} for d in drift_types], "next": todo}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--week", type=int, required=True, help="the latest scored week")
    ap.add_argument("--data", default=str(HERE / "work" / "sales.csv"))
    ap.add_argument("--tracking-uri", default=os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{HERE / 'work' / 'mlflow.db'}"))
    a = ap.parse_args()

    pred = pd.read_csv(monitor.PRED_DIR / f"week_{a.week}.csv")
    version = str(pred.model_version.astype(str).iloc[0])
    scored = [w["week"] for w in monitor.scored_weeks(version, a.tracking_uri) if w["week"] <= a.week]
    weeks = scored[-monitor.PERSIST:]
    sales = pd.read_csv(a.data)
    preds = pd.concat([pd.read_csv(monitor.PRED_DIR / f"week_{w}.csv") for w in weeks])[[*KEYS, "week", "pred"]]

    psi = monitor.drift_for_week(sales, a.week)
    types = []
    if psi:
        concept = {k.removeprefix("psi_concept_"): {"psi": psi[k], "status": drift.status(psi[k])} for k in monitor.CONCEPT_KEYS if k in psi}
        depth = {"psi": psi[monitor.DEPTH_KEY], "status": drift.status(psi[monitor.DEPTH_KEY])} if monitor.DEPTH_KEY in psi else None
        types = drift.classify(drift.assess(monitor.drift_weeks(version, a.tracking_uri)), concept, depth)

    rep = diagnose(sales, preds, weeks, types)
    out = HERE / "work" / "triage"
    out.mkdir(parents=True, exist_ok=True)
    (out / f"week_{a.week}.json").write_text(json.dumps(rep, indent=2, default=str))
    try:                                            # keep the verdict with the model's monitoring history
        c = monitor.MlflowClient()
        monitor.mlflow.set_tracking_uri(a.tracking_uri)
        c.set_tag(monitor._monitoring_run(c, version), f"triage_week_{a.week}", rep["verdict"])
    except Exception as e:                          # never let the tag break the run
        print(f"(could not tag the monitoring run: {e})")

    print(f"TRIAGE week {a.week} (model v{version}, flagged weeks {weeks}): {rep['verdict']}")
    for c in rep["checks"]:
        print(f"  [{'OK' if c['ok'] else '!!'}] {c['check']}: {c['detail']}")
    for t in rep["next"]:
        print(f"  -> {t}")
    return 0 if rep["proceed_to_retrain"] else 4


if __name__ == "__main__":
    sys.exit(main())
