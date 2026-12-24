#!/bin/bash
# Retrain after drift, inside the running stack. Run it AFTER `demo.sh week 125..128`.
#   ./retrain.sh [GOLDEN_WEEKS=2] [VAL_WEEKS=1] [TEST_WEEKS=1] [TRAIN_WEEKS=all]
# 1 freeze the newest real weeks as golden v2   2 train a challenger on the weeks before them   3 gate it against champion v1
S=$(cd "$(dirname "$0")" && pwd); ROOT=$(dirname "$S"); D=$S/data/demo; PY=$ROOT/.venv/bin/python
G=${1:-2}; V=${2:-1}; T=${3:-1}; W=${4:-}   # 4th arg = rolling window in weeks (empty = all history)
WIN=""; [ -n "$W" ] && WIN="--train-weeks $W"
export MLFLOW_TRACKING_URI=http://127.0.0.1:5001 PUSHGATEWAY_URL=http://127.0.0.1:9091 MLFLOW_DISABLE_AGENT_HINT=1
export AWS_ACCESS_KEY_ID=minio AWS_SECRET_ACCESS_KEY=minio123 MLFLOW_S3_ENDPOINT_URL=http://127.0.0.1:9010
cd $D || exit 1
[ -f work/hist_actual.csv ] || { echo "run demo.sh setup and the drift weeks first"; exit 1; }
$PY -c "import pandas as pd; d=pd.read_csv('work/hist_actual.csv'); print('data through week', d.week.max())"
[ -f work/golden/golden_v2.csv ] && { echo "golden v2 already exists (frozen). run demo.sh setup to start over"; exit 1; }
echo "== 1. freeze the newest $G real weeks as golden v2"
$PY -m promotion.golden --version v2 --data work/hist_actual.csv --from-data --last-weeks $G 2>&1 | grep -E "frozen|Error|error"
echo "== 2. train a challenger on the weeks before golden (validation $V wk, test $T wk)"
$PY -m training.train_tracked --data work/hist_actual.csv --val-weeks $V --test-weeks $T --golden v2 $WIN 2>&1 | grep -E "holding|registered|Error"
echo "== 3. gate it against champion v1 on golden v2"
$PY -m promotion.gate --golden v2 --data work/hist_actual.csv 2>&1 | grep -E "decision|OK|FAIL"
