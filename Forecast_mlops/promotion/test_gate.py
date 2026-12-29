"""Stage 4 tests. Uses a THROWAWAY MLflow database in a temp folder - the real registry is not touched.
Run: python -m promotion.test_gate"""
import os
import shutil
import tempfile
from pathlib import Path

import pandas as pd
from mlflow import MlflowClient

from promotion import golden
from promotion import gate
from training import train as T
from training.train_tracked import track_run

HERE = Path(__file__).resolve().parents[1]
sales = pd.read_csv(os.environ.get("MLOPS_TEST_SALES", HERE / "work" / "sales.csv"))
gold = golden.load_golden(training_sales=sales)
ok_count = 0


def check(name, cond, extra=""):
    global ok_count
    print(("PASS " if cond else "FAIL "), name, extra)
    assert cond, name
    ok_count += 1


# ---- pure rules (no models needed) ----
base = {"wmape": 18.0, "bias": 0.0, "baseline_best": 30.0, "by_store": {1: 18.0, 2: 18.0}}
def with_(**kw): return {**base, **kw}

check("rules: equal model passes", gate.decide(with_(), base)[0])
check("rules: overall 2 pts worse is blocked", not gate.decide(with_(wmape=20.0), base)[0])
check("rules: overall 0.5 pt worse is allowed (noise)", gate.decide(with_(wmape=18.5), base)[0])
one_store = gate.decide(with_(wmape=18.2, by_store={1: 18.0, 2: 22.0}), base)
check("rules: overall fine but ONE store 4 pts worse is blocked", not one_store[0], one_store[1][-1]["detail"])
check("rules: not better than baseline is blocked (no champion)", not gate.decide(with_(wmape=31.0), None)[0])
check("rules: big bias is blocked", not gate.decide(with_(bias=8.0), None)[0])

# ---- the split follows the latest week (so new data is really trained on) ----
check("split: 120 weeks -> train<=100, val<=110 (unchanged from before)", T.split_weeks(sales) == (100, 110))
longer = pd.concat([sales, sales.assign(week=sales.week + 40)[lambda d: d.week > 120]])
check("split: 160 weeks -> train<=140, val<=150 (moves forward with new data)", T.split_weeks(longer) == (140, 150))

# ---- golden set safety ----
tmp = Path(tempfile.mkdtemp())
try:
    real_dir = golden.GOLDEN_DIR
    golden.GOLDEN_DIR = tmp / "golden"
    shutil.copytree(real_dir, golden.GOLDEN_DIR)
    (golden.GOLDEN_DIR / "golden_v1.csv").write_text((golden.GOLDEN_DIR / "golden_v1.csv").read_text().replace("\n121,", "\n122,", 1))
    try:
        golden.load_golden(); check("golden: edited file is refused", False)
    except SystemExit as e:
        check("golden: edited file is refused", "fingerprint" in str(e))
    golden.GOLDEN_DIR = real_dir
    try:
        golden.load_golden(training_sales=pd.concat([sales, gold.assign(price=1.0, promo_flag=0)[sales.columns]]))
        check("golden: overlap with training data is refused", False)
    except SystemExit as e:
        check("golden: overlap with training data is refused", "LEAK" in str(e))
    try:
        golden.build_golden(sales); check("golden: cannot be overwritten", False)
    except SystemExit:
        check("golden: cannot be overwritten", True)

    # a second golden version, built in a temp folder: later weeks, own seed/sha, found as the latest
    golden.GOLDEN_DIR = tmp / "golden_new"
    try:
        golden.GOLDEN_DIR.mkdir()
        shutil.copy(real_dir / "golden_v1.csv", golden.GOLDEN_DIR); shutil.copy(real_dir / "golden_v1.json", golden.GOLDEN_DIR)
        extended = pd.concat([sales, gold.assign(price=1.0, promo_flag=0)[sales.columns]])     # old golden weeks became real history
        golden.build_golden(extended, "v2", weeks=(141, 150))
        m2 = golden.golden_meta("v2")
        check("golden: v2 builds from later weeks, own seed and sha", m2["weeks"] == [141, 150] and m2["noise_seed"] == 4243
              and m2["sha256"] != golden.golden_meta("v1")["sha256"])
        check("golden: latest_version finds v2", golden.latest_version() == "v2" and golden.versions() == ["v1", "v2"])
        try:
            golden.load_golden("v1", training_sales=extended); check("golden: v1 is spent once its weeks are training data", False)
        except SystemExit as e:
            check("golden: v1 is spent once its weeks are training data", "LEAK" in str(e))
    finally:
        golden.GOLDEN_DIR = real_dir

    # ---- full flow on real models, throwaway registry ----
    os.chdir(tmp)                                   # MLflow writes artifacts to ./mlruns -> keep them in the temp folder
    uri = f"sqlite:///{tmp / 'test.db'}"
    c = MlflowClient(uri)
    rep = tmp / "reports"

    track_run(sales, "test", tracking_uri=uri)
    r1 = gate.run_gate(uri, gold, rep, meta=golden.golden_meta("v1"))
    check("flow: first model promoted (only has to beat baselines)", r1["decision"] == "promoted" and
          str(c.get_model_version_by_alias(gate.MODEL_NAME, "champion").version) == "1")
    t1 = c.get_model_version(gate.MODEL_NAME, "1").tags
    check("flow: model version records which golden set judged it",
          t1["gate_golden_version"] == "v1" and t1["gate_golden_sha256"] == golden.golden_meta("v1")["sha256"])

    track_run(sales, "test", params={**T.PARAMS, "max_iter": 15}, tracking_uri=uri)      # deliberately under-trained
    r2 = gate.run_gate(uri, gold, rep)
    check("flow: weak challenger is rejected", r2["decision"] == "rejected", r2["checks"][-2]["detail"])
    check("flow: champion untouched after rejection", str(c.get_model_version_by_alias(gate.MODEL_NAME, "champion").version) == "1")
    check("flow: rejected version carries the reasons", c.get_model_version(gate.MODEL_NAME, "2").tags["gate_passed"] == "False")

    track_run(sales, "test", params={**T.PARAMS, "learning_rate": 0.06}, tracking_uri=uri)   # similar quality
    r3 = gate.run_gate(uri, gold, rep)
    check("flow: similar-quality challenger promoted", r3["decision"] == "promoted", r3["checks"][-2]["detail"])
    check("flow: old champion kept as previous_champion (rollback)",
          str(c.get_model_version_by_alias(gate.MODEL_NAME, "previous_champion").version) == "1")
    check("flow: nothing to do when no challenger", gate.run_gate(uri, gold, rep)["decision"] == "nothing_to_do")
finally:
    os.chdir(HERE)
    shutil.rmtree(tmp, ignore_errors=True)
print(f"\nall {ok_count} gate checks passed")
