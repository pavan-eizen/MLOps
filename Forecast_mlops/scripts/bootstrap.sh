#!/bin/bash
# ONE-TIME seed of an empty registry, so the weekly workflow has a champion to run:
#   history (weeks 1-120) -> golden v1 -> train v1 -> gate -> forecast week 121 (saved, so week 121 can be scored later).
# Leaves work/sales.csv, work/golden/ and work/predictions/ ready to upload to DATA_S3_URI (the bootstrap workflow does that).
# Refuses to run if the registry already has a champion. Registry comes from MLFLOW_TRACKING_URI.
set -eu
PY=${PY:-python}
if $PY - <<'PYEOF'
import os, sys, mlflow
from mlflow import MlflowClient
mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "sqlite:///work/mlflow.db"))
try:
    MlflowClient().get_model_version_by_alias("weekly_forecast", "champion"); sys.exit(0)
except Exception:
    sys.exit(1)
PYEOF
then echo "a champion already exists in this registry - not seeding again"; exit 3; fi
echo "== history and golden v1"
make data PY=$PY
echo "== train v1"
$PY -m training.train_tracked
echo "== gate v1"
$PY -m promotion.gate --golden v1
echo "== forecast week 121 with the champion"
$PY -m inference.predict --synthetic-plan --week 121 --data work/sales.csv
echo "seeded: work/sales.csv (weeks 1-120), work/golden/, work/predictions/week_121.csv"
