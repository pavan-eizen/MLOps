"""MODEL HEALTH for the web page: a READ-ONLY view of what monitor.py logged, plus on-the-spot checks.

Nothing here writes to MLflow, to work/predictions or to sales.csv. It reuses the same rules as the weekly job
(monitoring.monitor.decide, monitoring.drift, monitoring.triage), so the page can never disagree with `scripts/loop.sh`.

    overview(...)    one model version: weekly WMAPE / bias / baseline / PSI, the three retrain rules, drift flags, status + advice
    check_week(...)  score ONE saved forecast against the actuals now (nothing is logged)
    plan_check(...)  BEFORE forecasting: is the planned price / promotion unusual, and is the forecast total plausible?
"""
import math
import threading
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from features.features import KEYS
from monitoring import drift, monitor, triage

_cache: dict = {}
_lock = threading.Lock()


def clean(x):
    """JSON-safe copy: numpy -> python, NaN/inf -> None."""
    if isinstance(x, dict):
        return {str(k): clean(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [clean(v) for v in x]
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating, float)):
        return None if not math.isfinite(float(x)) else float(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def load_sales(path: Path) -> pd.DataFrame:
    """sales.csv, re-read only when the file changed (the weekly job appends to it)."""
    path = Path(path)
    stamp = (path.stat().st_mtime_ns, path.stat().st_size)
    with _lock:
        if _cache.get(path, (None,))[0] != stamp:
            _cache[path] = (stamp, pd.read_csv(path))
        return _cache[path][1]


def _client(uri: str) -> MlflowClient:
    mlflow.set_tracking_uri(uri)
    return MlflowClient()


def model_versions(uri: str) -> list[dict]:
    c = _client(uri)
    by_version: dict = {}
    for alias, v in c.get_registered_model(monitor.MODEL_NAME).aliases.items():
        by_version.setdefault(str(v), []).append(alias)
    out = []
    for mv in c.search_model_versions(f"name='{monitor.MODEL_NAME}'"):
        t = mv.tags
        out.append({"version": str(mv.version), "aliases": by_version.get(str(mv.version), []), "gate_passed": t.get("gate_passed"),
                    "golden_wmape": float(t["gate_golden_wmape"]) if "gate_golden_wmape" in t else None,
                    "golden_version": t.get("gate_golden_version"), "failed_rules": t.get("gate_failed_rules")})
    return sorted(out, key=lambda v: int(v["version"]), reverse=True)


def rule_table(weeks: list[dict], reference: float) -> list[dict]:
    """The three retrain rules of monitor.decide, each with its value in each of the last PERSIST weeks."""
    last = sorted(weeks, key=lambda w: w["week"])[-monitor.PERSIST:]
    limit = reference + monitor.WMAPE_MARGIN
    rules = [
        {"rule": "accuracy", "text": f"WMAPE above {limit:.1f}% (reference {reference:.1f}% + {monitor.WMAPE_MARGIN:g} pts)",
         "per_week": [{"week": w["week"], "value": w["wmape"], "breached": w["wmape"] > limit} for w in last]},
        {"rule": "bias", "text": f"|bias| above {monitor.BIAS_LIMIT:g}%, same direction both weeks",
         "per_week": [{"week": w["week"], "value": w["bias"], "breached": abs(w["bias"]) > monitor.BIAS_LIMIT} for w in last]},
        {"rule": "baseline", "text": "WMAPE no better than 'same as last week'",
         "per_week": [{"week": w["week"], "value": w["wmape"] - w["baseline_wmape"], "breached": w["wmape"] >= w["baseline_wmape"]} for w in last]},
    ]
    for r in rules:
        pw = r["per_week"]
        same_dir = r["rule"] != "bias" or all(x["value"] > 0 for x in pw) or all(x["value"] < 0 for x in pw)
        r["fired"] = len(pw) == monitor.PERSIST and all(x["breached"] for x in pw) and same_dir
        r["breached_now"] = bool(pw) and pw[-1]["breached"]
    return rules


def _preds_for(pred_dir: Path, weeks: list[int], version: str) -> pd.DataFrame:
    frames = []
    for w in weeks:
        p = Path(pred_dir) / f"week_{w}.csv"
        if p.exists():
            f = pd.read_csv(p)
            if (f.model_version.astype(str) == str(version)).all():
                frames.append(f[[*KEYS, "week", "pred"]])
    return pd.concat(frames) if frames else pd.DataFrame(columns=[*KEYS, "week", "pred"])


def overview(uri: str, version: str, sales: pd.DataFrame, pred_dir: Path) -> dict:
    version = str(version)
    weeks = monitor.scored_weeks(version, uri)
    out: dict = {"version": version, "weeks": weeks, "thresholds": {
        "wmape_margin": monitor.WMAPE_MARGIN, "bias_limit": monitor.BIAS_LIMIT, "persist": monitor.PERSIST,
        "psi_watch": drift.PSI_WATCH, "psi_drift": drift.PSI_DRIFT}}
    if not weeks:
        return clean({**out, "status": "NO_DATA", "headline": f"No scored weeks for model v{version} yet",
                      "advice": ["Run the weekly monitor once a forecast week has real sales: python -m monitoring.monitor --week N"],
                      "drift_flags": [], "rules": [], "psi": []})
    try:
        ref = monitor.reference_wmape(version, uri, None)
    except SystemExit:
        ref = None
    keys = monitor.PSI_KEYS + monitor.CONCEPT_KEYS + (monitor.DEPTH_KEY,)
    hist = monitor._history(version, uri, keys)
    out["psi"] = [{"week": w, **{k.removeprefix("psi_"): v for k, v in vals.items()}} for w, vals in sorted(hist.items())]
    out["reference_wmape"] = ref
    if ref is None:
        return clean({**out, "status": "UNKNOWN", "headline": f"Model v{version} has no gate_golden_wmape tag",
                      "advice": ["This version never went through the gate, so there is no reference accuracy to compare with."],
                      "drift_flags": [], "rules": []})

    action, reasons, rolling = monitor.decide(weeks, ref)
    rules = rule_table(weeks, ref)
    flags = []
    if hist:
        latest = hist[max(hist)]
        concept = {k.removeprefix("psi_concept_"): {"psi": latest[k], "status": drift.status(latest[k])} for k in monitor.CONCEPT_KEYS if k in latest}
        depth = ({"psi": latest[monitor.DEPTH_KEY], "status": drift.status(latest[monitor.DEPTH_KEY])} if monitor.DEPTH_KEY in latest else None)
        flags = drift.classify(drift.assess(monitor.drift_weeks(version, uri)), concept, depth)
    out.update(rolling_wmape=rolling, rules=rules, reasons=reasons, drift_flags=flags, latest=weeks[-1])

    triage_out = None
    if action == "retrain":
        flagged = [w["week"] for w in weeks[-monitor.PERSIST:]]
        try:
            triage_out = triage.diagnose(sales, _preds_for(pred_dir, flagged, version), flagged, flags)
        except Exception as e:                                       # the page must still answer if the forecasts are gone
            triage_out = {"error": f"could not run triage: {e}"}
        out["triage"] = triage_out

    watch = any(r["breached_now"] for r in rules) or bool(flags)
    if action == "retrain":
        status = "RETRAIN"
        headline = f"Model v{version} needs attention: {len(reasons)} retrain rule(s) fired"
        if triage_out and "verdict" in triage_out:
            advice = [f"Triage verdict: {triage_out['verdict']}"] + list(triage_out["next"])
            if not triage_out["proceed_to_retrain"]:
                headline = f"Model v{version}: the rules fired, but triage says do NOT retrain yet ({triage_out['verdict']})"
        else:
            advice = ["Validate the flagged weeks and find the cause before retraining: python -m monitoring.triage --week N"]
    elif watch:
        status = "WATCH"
        headline = f"Model v{version} is still fine, but something is moving"
        advice = ["No retrain rule has fired. Keep the champion and look again next week."]
        advice += [f"{d['type'].replace('_', ' ')} drift [{d['level']}]: {d['action']}" for d in flags]
    else:
        status = "HEALTHY"
        headline = f"Model v{version} is working fine"
        advice = ["Keep the champion. Nothing to do."]
    return clean({**out, "status": status, "headline": headline, "advice": advice})


def forecast_weeks(sales: pd.DataFrame, pred_dir: Path) -> list[dict]:
    """Saved forecasts and whether the real sales of that week are in sales.csv yet (only those can be scored)."""
    have = set(sales.week.unique())
    out = []
    for p in sorted(Path(pred_dir).glob("week_*.csv"), key=lambda q: int(q.stem.split("_")[1])):
        w = int(p.stem.split("_")[1])
        v = pd.read_csv(p, usecols=["model_version"]).model_version.astype(str).unique()
        out.append({"week": w, "model_version": v[0] if len(v) == 1 else "mixed", "has_actuals": w in have})
    return out


def check_week(uri: str, week: int, sales: pd.DataFrame, pred_dir: Path) -> dict:
    """Score one saved forecast against the actuals NOW. Same maths as monitor.score_week; nothing is logged."""
    path = Path(pred_dir) / f"week_{week}.csv"
    if not path.exists():
        raise LookupError(f"no saved forecast for week {week}")
    pred = pd.read_csv(path)
    versions = pred.model_version.astype(str).unique()
    if len(versions) != 1:
        raise ValueError(f"forecast file mixes model versions {list(versions)}")
    if week not in set(sales.week.unique()):
        raise LookupError(f"the real sales of week {week} are not in sales.csv yet, so it cannot be scored")
    version = versions[0]
    s = monitor.score_week(pred[[*KEYS, "week", "pred"]], sales, week)
    try:
        ref = monitor.reference_wmape(version, uri, None)
    except SystemExit:
        ref = None
    j = pred.merge(sales[sales.week == week][[*KEYS, "units"]], on=KEYS)
    spread = {}
    for col in ("store_id", "product_id"):
        share, top = triage.concentration(j, col)
        spread[col] = {"share": share, "top": top, "concentrated": share > triage.CONCENTRATED}
    checks = [{"check": "beats 'same as last week'", "ok": bool(s["wmape"] < s["baseline_wmape"]),
               "detail": f"WMAPE {s['wmape']:.2f}% vs {s['baseline_wmape']:.2f}%"},
              {"check": f"|bias| within {monitor.BIAS_LIMIT:g}%", "ok": abs(s["bias"]) <= monitor.BIAS_LIMIT, "detail": f"{s['bias']:+.2f}%"}]
    if ref is not None:
        checks.insert(0, {"check": f"WMAPE within reference + {monitor.WMAPE_MARGIN:g} pts", "ok": s["wmape"] <= ref + monitor.WMAPE_MARGIN,
                          "detail": f"{s['wmape']:.2f}% vs limit {ref + monitor.WMAPE_MARGIN:.2f}% (reference {ref:.2f}%)"})
    worst = sorted(s["by_store"].items(), key=lambda kv: -kv[1])
    return clean({"week": week, "model_version": version, "wmape": s["wmape"], "bias": s["bias"], "baseline_wmape": s["baseline_wmape"],
                  "reference_wmape": ref, "rows": s["rows"], "checks": checks, "spread": spread,
                  "by_store": [{"store_id": int(k), "wmape": v} for k, v in worst],
                  "note": "A single week is only a hint: the retrain rules need the problem in each of the last "
                          f"{monitor.PERSIST} weeks. Nothing was logged."})


def plan_check(history: pd.DataFrame, plan: pd.DataFrame, forecast_total: float | None) -> dict:
    """BEFORE the forecast: is the planned price/promotion unusual vs the last 52 weeks, and is the forecast total plausible?"""
    res = drift.check_plan(history, plan)
    checks = [{"name": f, "psi": r["psi"], "status": r["status"], "usual": r.get("ref_mean"), "planned": r.get("cur_mean")} for f, r in res.items()]
    fr = drift.forecast_vs_recent(forecast_total, history) if forecast_total is not None else None
    bad = [c["name"] for c in checks if c["status"] != "stable"] + (["forecast_total"] if fr and fr["status"] != "stable" else [])
    return clean({"rows": len(plan), "checks": checks, "forecast_vs_recent": fr, "status": "WATCH" if bad else "OK", "flagged": bad,
                  "advice": ("Looks like a normal week: use the forecast." if not bad else
                             "Something is unusual: " + ", ".join(bad) + ". Check the plan (typo? new promotion?) before trusting the forecast.")})
