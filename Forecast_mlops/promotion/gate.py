"""Stage 4b - the PROMOTION GATE: decides whether the `challenger` may become the `champion`.

Both models are scored on the frozen golden set. Rules (starting values, tune on real data):
    always       : model WMAPE must beat the better of the two simple baselines
                   |bias| must be within BIAS_LIMIT %
    if a champion exists: overall WMAPE no more than MAX_OVERALL_REGRESSION points worse
                          NO store more than MAX_STORE_REGRESSION points worse
Pass  -> alias `champion` moves to the challenger; the old champion keeps alias `previous_champion` (rollback = move it back).
Fail  -> champion untouched; the challenger is tagged with the reasons and its `challenger` alias is removed.
Every decision is saved to work/gate_reports/ and as tags on the model version, including WHICH golden set
(version + sha256) it was judged on - scores from different golden versions are not comparable.

Run:  python -m promotion.gate                    (uses the latest golden version)
      python -m promotion.gate --golden v1        (uses a specific one)
"""
import argparse
import os
import json
from datetime import datetime, timezone
from pathlib import Path

import mlflow
import numpy as np
import pandas as pd
from mlflow import MlflowClient

from common import metrics as M
from features.features import FEATURES, TARGET
from promotion.golden import golden_meta, latest_version, load_golden

MODEL_NAME = os.environ.get("MLFLOW_MODEL_NAME", "weekly_forecast")
MAX_OVERALL_REGRESSION = 1.0     # WMAPE points
MAX_STORE_REGRESSION = 3.0       # WMAPE points, any single store
BIAS_LIMIT = 5.0                 # percent
HERE = Path(__file__).resolve().parents[1]


def score(model, gold: pd.DataFrame) -> dict:
    pred = np.clip(model.predict(gold[FEATURES]), 0, None)
    g = gold.assign(pred=pred)
    return {"wmape": M.wmape(g[TARGET], pred), "bias": M.bias(g[TARGET], pred),
            "by_store": M.wmape_by_group(g, "store_id").to_dict(),
            "baseline_best": min(M.wmape(g[TARGET], g["lag_1"]), M.wmape(g[TARGET], g["lag_52"]))}


def decide(chall: dict, champ: dict | None) -> tuple[bool, list[dict]]:
    """Pure function: scores in, (passed, list of checks) out."""
    checks = [
        {"rule": "beats the better baseline", "ok": bool(chall["wmape"] < chall["baseline_best"]),
         "detail": f"model {chall['wmape']:.2f}% vs best baseline {chall['baseline_best']:.2f}%"},
        {"rule": f"|bias| <= {BIAS_LIMIT}%", "ok": bool(abs(chall["bias"]) <= BIAS_LIMIT), "detail": f"bias {chall['bias']:+.2f}%"},
    ]
    if champ is not None:
        d = chall["wmape"] - champ["wmape"]
        checks.append({"rule": f"overall WMAPE at most {MAX_OVERALL_REGRESSION} pt worse than champion",
                       "ok": bool(d <= MAX_OVERALL_REGRESSION),
                       "detail": f"challenger {chall['wmape']:.2f}% vs champion {champ['wmape']:.2f}% ({d:+.2f})"})
        diffs = {s: chall["by_store"][s] - champ["by_store"][s] for s in champ["by_store"]}
        worst = max(diffs, key=diffs.get)
        checks.append({"rule": f"no store more than {MAX_STORE_REGRESSION} pt worse", "ok": bool(diffs[worst] <= MAX_STORE_REGRESSION),
                       "detail": f"worst: store {worst} ({diffs[worst]:+.2f} pt)"})
    return all(c["ok"] for c in checks), checks


def run_gate(tracking_uri: str, golden: pd.DataFrame, report_dir: Path | None = None, meta: dict | None = None) -> dict:
    """`meta` = golden.golden_meta(version); when given, the golden version and sha256 are recorded with the decision."""
    mlflow.set_tracking_uri(tracking_uri)
    c = MlflowClient()

    def version_of(alias):
        try:
            return c.get_model_version_by_alias(MODEL_NAME, alias).version
        except Exception:
            return None

    chall_v, champ_v = version_of("challenger"), version_of("champion")
    if chall_v is None:
        return {"decision": "nothing_to_do", "reason": "no challenger"}
    if chall_v == champ_v:
        return {"decision": "nothing_to_do", "reason": "challenger is already champion"}

    chall = score(mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{chall_v}"), golden)
    champ = score(mlflow.pyfunc.load_model(f"models:/{MODEL_NAME}/{champ_v}"), golden) if champ_v else None
    passed, checks = decide(chall, champ)
    if meta:                                          # the model's own record must show it never saw the golden weeks
        params = c.get_run(c.get_model_version(MODEL_NAME, chall_v).run_id).data.params
        if "last_week" in params:
            trained_to, golden_from = int(float(params["last_week"])), int(meta["weeks"][0])
            clean = trained_to < golden_from
            checks.append({"rule": "trained only on weeks before the golden set", "ok": clean,
                           "detail": f"trained through week {trained_to}, golden starts week {golden_from}"})
            passed = passed and clean

    result = {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"), "challenger": chall_v, "champion_before": champ_v,
              "decision": "promoted" if passed else "rejected", "checks": checks,
              "golden_wmape": {"challenger": chall["wmape"], "champion": champ["wmape"] if champ else None}}
    if meta:
        result["golden"] = {"version": meta["version"], "sha256": meta["sha256"], "weeks": meta["weeks"]}
    d = report_dir or HERE / "work" / "gate_reports"
    d.mkdir(parents=True, exist_ok=True)
    (d / f"v{chall_v}.json").write_text(json.dumps(result, indent=2))
    tags = {"gate_passed": passed, "gate_golden_wmape": round(chall["wmape"], 2),
            "gate_failed_rules": "; ".join(x["rule"] for x in checks if not x["ok"])}
    if meta:
        tags.update({"gate_golden_version": meta["version"], "gate_golden_sha256": meta["sha256"]})
    for k, v in tags.items():
        c.set_model_version_tag(MODEL_NAME, chall_v, k, str(v))
    if passed:
        if champ_v:
            c.set_registered_model_alias(MODEL_NAME, "previous_champion", champ_v)
        c.set_registered_model_alias(MODEL_NAME, "champion", chall_v)
    c.delete_registered_model_alias(MODEL_NAME, "challenger")

    return result


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--golden", default=None, help="golden version, e.g. v2 (default: the latest one)")
    ap.add_argument("--data", default=str(HERE / "work" / "sales.csv"), help="the sales file the challenger was trained from")
    a = ap.parse_args()
    version = a.golden or latest_version()
    sales = pd.read_csv(a.data)
    first = golden_meta(version)["weeks"][0]
    # a golden set frozen from the data file lives inside it; compare against the part that is meant for training
    gold = load_golden(version, training_sales=sales[sales.week < first])
    print(f"golden set: {version}")
    r = run_gate(os.environ.get("MLFLOW_TRACKING_URI", f"sqlite:///{HERE / 'work' / 'mlflow.db'}"), gold, meta=golden_meta(version))
    print(f"decision: {r['decision']}" + (f"  (challenger v{r['challenger']}, champion before: {r['champion_before']})" if "checks" in r else f" - {r['reason']}"))
    for x in r.get("checks", []):
        print(f"  [{'OK' if x['ok'] else 'FAIL'}] {x['rule']}: {x['detail']}")


if __name__ == "__main__":
    main()
