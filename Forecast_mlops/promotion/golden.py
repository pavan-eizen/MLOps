"""Stage 4a - the GOLDEN SET: a frozen exam that no model is ever trained or tuned on.

Ours = weeks 121-140, generated AFTER the training data with its own noise seed (so it is genuinely new).
Its features are built from the earlier history (lags need it), but its answers (units) are never in training.

Frozen means: written once to work/golden/golden_v1.csv with a SHA-256 in golden_v1.json.
`load_golden()` re-checks that fingerprint every time. A change = a NEW version (golden_v2), never an edit.

Two ways to make a golden set:
    generated   weeks AFTER all the data, made by the data generator (this project's synthetic data)
    --from-data the most recent real weeks of a data file, frozen - the right choice after a drift, so the exam is the NEW regime

Run once per version:
    python -m promotion.golden                                  -> golden_v1, the 20 weeks right after work/sales.csv
    python -m promotion.golden --version v2                     -> golden_v2, the 20 weeks right after the (newer) sales.csv
    python -m promotion.golden --version v2 --weeks 161 180     -> explicit weeks
When new data turns the old golden weeks into training data, the old version is spent (load_golden raises LEAK):
create the next version from weeks AFTER all training data.
"""
import argparse
import hashlib
import json
import os
import re
from pathlib import Path

import pandas as pd

from ingestion.data_gen import make_sales
from features.features import FEATURES, KEYS, TARGET, build_features, check_no_leakage

GOLDEN_DIR = Path(os.environ.get("MLOPS_GOLDEN_DIR", Path(__file__).resolve().parents[1] / "work" / "golden"))
GOLDEN_SEED = 4242
WEEKS = (121, 140)          # default weeks for golden_v1 when called without `weeks`
N_WEEKS = 20                # length of a golden block


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _version_number(version: str) -> int:
    m = re.fullmatch(r"v(\d+)", version)
    if not m:
        raise SystemExit(f"golden version must look like v1, v2, ... (got {version!r})")
    return int(m.group(1))


def versions() -> list[str]:
    """All golden versions on disk, oldest first."""
    found = [p.stem.removeprefix("golden_") for p in GOLDEN_DIR.glob("golden_v*.csv")]
    return sorted(found, key=_version_number)


def latest_version() -> str:
    found = versions()
    if not found:
        raise SystemExit("no golden set exists yet - run: python -m promotion.golden")
    return found[-1]


def golden_meta(version: str = "v1") -> dict:
    """The saved description of a golden version (weeks, sha256, seed, ...). Used to tag model versions."""
    return json.loads((GOLDEN_DIR / f"golden_{version}.json").read_text())


def build_golden(sales: pd.DataFrame, version: str = "v1", weeks: tuple[int, int] | None = None,
                 seed: int | None = None, reason: str | None = None) -> Path:
    """Create a NEW frozen golden version. `weeks` defaults to WEEKS for v1 and to the N_WEEKS right after `sales` otherwise."""
    csv, meta = GOLDEN_DIR / f"golden_{version}.csv", GOLDEN_DIR / f"golden_{version}.json"
    if csv.exists():
        raise SystemExit(f"{csv.name} already exists. The golden set is frozen - create a new version, don't overwrite.")
    n = _version_number(version)
    if weeks is None:
        weeks = WEEKS if version == "v1" else (int(sales.week.max()) + 1, int(sales.week.max()) + N_WEEKS)
    seed = GOLDEN_SEED + n - 1 if seed is None else seed          # v1 keeps the original seed
    new = make_sales(weeks[0], weeks[1], noise_seed=seed)
    assert new.week.min() > sales.week.max(), "golden weeks must come AFTER every training week"
    full = pd.concat([sales, new], ignore_index=True)
    feats = build_features(full)
    check_no_leakage(full, feats)
    gold = feats[feats.week >= weeks[0]].dropna(subset=FEATURES)
    gold = gold[["week", *KEYS, *FEATURES[2:], TARGET]].sort_values(["week", *KEYS]).reset_index(drop=True)
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    gold.to_csv(csv, index=False)
    meta.write_text(json.dumps({"version": version, "sha256": _sha(csv), "rows": len(gold), "weeks": list(weeks),
                                "noise_seed": seed,
                                "reason": reason or f"golden {version}: fresh weeks after training data (training data ends at week {int(sales.week.max())})"},
                               indent=2))
    return csv


def build_golden_from_data(sales: pd.DataFrame, version: str, last_weeks: int = 4, reason: str | None = None) -> Path:
    """Freeze the MOST RECENT `last_weeks` real weeks of `sales` as a new golden version. Use this after a drift: the exam is then
    the CURRENT regime, not the old one. Training must stop before the first golden week
    (`python -m training.train_tracked --golden <version>` does that; the gate checks it from the model's training record)."""
    csv, meta = GOLDEN_DIR / f"golden_{version}.csv", GOLDEN_DIR / f"golden_{version}.json"
    if csv.exists():
        raise SystemExit(f"{csv.name} already exists. The golden set is frozen - create a new version, don't overwrite.")
    _version_number(version)
    last = int(sales.week.max())
    first = last - last_weeks + 1
    if last_weeks < 1 or first <= 52:
        raise SystemExit("not enough history: the golden weeks need at least 52 earlier weeks for the lag features")
    feats = build_features(sales)
    check_no_leakage(sales, feats)
    gold = feats[feats.week >= first].dropna(subset=FEATURES)
    gold = gold[["week", *KEYS, *FEATURES[2:], TARGET]].sort_values(["week", *KEYS]).reset_index(drop=True)
    GOLDEN_DIR.mkdir(parents=True, exist_ok=True)
    gold.to_csv(csv, index=False)
    meta.write_text(json.dumps({"version": version, "sha256": _sha(csv), "rows": len(gold), "weeks": [first, last], "noise_seed": None,
                                "source": "data",
                                "reason": reason or f"golden {version}: the most recent {last_weeks} real weeks ({first}-{last}), frozen; "
                                                    f"training must end at week {first - 1}"}, indent=2))
    return csv


def load_golden(version: str = "v1", training_sales: pd.DataFrame | None = None) -> pd.DataFrame:
    """Load the golden set, proving it is unchanged and (optionally) that it does not overlap the training data."""
    csv, meta = GOLDEN_DIR / f"golden_{version}.csv", GOLDEN_DIR / f"golden_{version}.json"
    if _sha(csv) != json.loads(meta.read_text())["sha256"]:
        raise SystemExit("golden set fingerprint changed - it has been edited. Refusing to use it.")
    gold = pd.read_csv(csv)
    if training_sales is not None:
        overlap = gold[["week", *KEYS]].merge(training_sales[["week", *KEYS]], how="inner")
        if len(overlap):
            raise SystemExit(f"LEAK: {len(overlap)} golden rows also appear in the training data")
    return gold


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--version", default="v1")
    ap.add_argument("--weeks", nargs=2, type=int, metavar=("FIRST", "LAST"), default=None)
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--data", default=str(Path(__file__).resolve().parents[1] / "work" / "sales.csv"))
    ap.add_argument("--from-data", action="store_true", help="freeze the most recent real weeks of --data (use after a drift)")
    ap.add_argument("--last-weeks", type=int, default=4, help="with --from-data: how many recent weeks to freeze (default 4)")
    a = ap.parse_args()
    sales = pd.read_csv(a.data)
    if a.from_data:
        p = build_golden_from_data(sales, a.version, a.last_weeks)
        g = load_golden(a.version, training_sales=sales[sales.week < golden_meta(a.version)["weeks"][0]])
    else:
        p = build_golden(sales, a.version, tuple(a.weeks) if a.weeks else None, a.seed)
        g = load_golden(a.version, training_sales=sales)
    print(f"frozen {p.name}: {len(g):,} rows, weeks {g.week.min()}-{g.week.max()}, sha256 {_sha(p)[:16]}...")
