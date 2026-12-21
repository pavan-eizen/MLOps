#!/bin/bash
# Drift demo against the running stack (run ./up.sh first).
#   ./demo.sh setup     reset everything, train a good model, run the normal weeks 121-124 (healthy dashboard)
#   ./demo.sh week 125  run ONE more week (predict + monitor). Weeks 125-128 carry the demand drop (-30%).
# Uses a throw-away copy of the code in stack/data/demo, so the project's own work/ folder is never written.
S=$(cd "$(dirname "$0")" && pwd); ROOT=$(dirname "$S"); D=$S/data/demo; PY=$ROOT/.venv/bin/python
export MLFLOW_TRACKING_URI=http://127.0.0.1:5001 PUSHGATEWAY_URL=http://127.0.0.1:9091 MLFLOW_DISABLE_AGENT_HINT=1
export AWS_ACCESS_KEY_ID=minio AWS_SECRET_ACCESS_KEY=minio123 MLFLOW_S3_ENDPOINT_URL=http://127.0.0.1:9010

run_week() {   # $1 = week number
  cd $D; w=$1
  $PY - <<PYEOF
import pandas as pd
base = pd.read_csv("work/sales.csv"); new = pd.read_csv("work/new_weeks.csv")
pd.concat([base, new[new.week < $w]]).to_csv("work/hist.csv", index=False)
pd.concat([base, new[new.week <= $w]]).to_csv("work/hist_actual.csv", index=False)
new[new.week == $w][["store_id","product_id","promo_flag","price"]].to_csv("work/plan.csv", index=False)
PYEOF
  echo "---- week $w"
  $PY -m inference.predict --plan work/plan.csv --week $w --data work/hist.csv 2>&1 | grep -E "^champion|drift check"
  $PY -m monitoring.monitor --week $w --data work/hist_actual.csv 2>&1 | grep -E "^week|^reference|^drift this|EARLY|RETRAIN|OK -|pushed|could not|  -"
}

case "$1" in
setup)
  set -e
  $S/down.sh > /dev/null; rm -rf $S/data/prom $S/data/pushgw $S/data/demo; $S/up.sh > /dev/null 2>&1; sleep 25
  curl -s -m 5 -X DELETE -H "Authorization: Token forecast-demo-token" http://127.0.0.1:8080/api/projects/1 -o /dev/null || true
  mkdir -p $D/work
  for f in common features inference ingestion monitoring promotion training validation; do cp -r $ROOT/$f $D/; done
  cp $ROOT/work/sales.csv $D/work/sales.csv; cd $D
  echo "== train, freeze the golden set, gate"
  $PY -m training.train_tracked 2>&1 | grep -E "registered" || true
  $PY -m promotion.golden --version v1 > /dev/null 2>&1
  $PY -m promotion.gate --golden v1 2>&1 | grep -E "decision"
  $PY - <<PYEOF
import pandas as pd
from monitoring.stress_test import make_scenario
W = range(121, 129)
pre, post = make_scenario(weeks=W), make_scenario(weeks=W, demand=0.7)
pd.concat([pre[pre.week < 125], post[post.week >= 125]]).to_csv("work/new_weeks.csv", index=False)
PYEOF
  set +e
  for w in 121 122 123 124; do run_week $w; sleep 16; done
  echo; echo "Ready. Healthy so far (weeks 121-124). Now run live:  stack/demo.sh week 125   then 126, 127, 128"
  ;;
week) run_week $2 ;;
*) echo "usage: demo.sh setup | demo.sh week N"; exit 1 ;;
esac
