#!/bin/bash
# Watch the weekly loop in the Model health page AND in MLflow / Grafana, one week at a time.
#
# DEFAULT (stack mode): runs stack/demo.sh, so every step is written to the MLflow server on :5001, Pushgateway ->
# Prometheus -> Grafana, and the health page (http://127.0.0.1:8770/health) reads that same MLflow server. Needs ./stack/up.sh.
#   scripts/ui_demo.sh serve        start the health page on the stack as it is NOW (no reset)
#   scripts/ui_demo.sh setup        RESET the stack demo (stack/demo.sh setup: restarts the stack, train v1, weeks 121-124) + start the page
#   scripts/ui_demo.sh week 125     forecast + score ONE more week (125-128 carry the -30% demand drop); everything updates
#   scripts/ui_demo.sh stop         stop the health page
#
# ISOLATED=1 scripts/ui_demo.sh ...  the older throw-away mode: own sqlite registry in stack/data/ui_demo, nothing is sent to
#                                    MLflow :5001 / Grafana, the project's work/ folder and the stack are never touched.
ROOT=$(cd "$(dirname "$0")/.." && pwd); PY=${PY:-$ROOT/.venv/bin/python}; PORT=${PORT:-8770}
if [ -z "$ISOLATED" ]; then
  SD=$ROOT/stack/data/demo; PIDF=$ROOT/stack/data/ui_health.pid
  export MLFLOW_TRACKING_URI=http://127.0.0.1:5001 PUSHGATEWAY_URL=http://127.0.0.1:9091 MLFLOW_DISABLE_AGENT_HINT=1
  export AWS_ACCESS_KEY_ID=minio AWS_SECRET_ACCESS_KEY=minio123 MLFLOW_S3_ENDPOINT_URL=http://127.0.0.1:9010
  stack_up() { curl -s -m 4 -o /dev/null http://127.0.0.1:5001/health || { echo "MLflow on :5001 is not running - start the stack first: stack/up.sh"; exit 1; }; }
  stop_page() { ISOLATED=1 "$0" stop > /dev/null 2>&1; [ -f $PIDF ] && kill $(cat $PIDF) 2>/dev/null; rm -f $PIDF; }
  serve() {
    stack_up; [ -f $SD/work/hist_actual.csv ] || { echo "no demo data yet - run: scripts/ui_demo.sh setup"; exit 1; }
    stop_page; sleep 1
    cd $ROOT; SALES_CSV=$SD/work/hist_actual.csv PORT=$PORT nohup $PY -m serving.app > $ROOT/stack/data/ui_health.log 2>&1 &
    echo $! > $PIDF; sleep 6
    echo "Health page: http://127.0.0.1:$PORT/health   MLflow: http://127.0.0.1:5001   Grafana: http://127.0.0.1:3000"
  }
  case "$1" in
  serve) serve ;;
  setup) stack_up; "$ROOT/stack/demo.sh" setup && serve
         echo "Next: scripts/ui_demo.sh week 125   then 126, 127, 128" ;;
  week)  stack_up; "$ROOT/stack/demo.sh" week "$2"
         curl -s -m 5 -X POST http://127.0.0.1:$PORT/api/reload > /dev/null 2>&1 || echo "(health page is not running: scripts/ui_demo.sh serve)" ;;
  stop)  stop_page; echo stopped ;;
  *) echo "usage: ui_demo.sh serve | setup | week N | stop      (ISOLATED=1 for the throw-away mode)"; exit 1 ;;
  esac
  exit
fi
# ---------------------------------------------------------------- ISOLATED mode (the original script)
# Watch the weekly loop in the Model health page, one week at a time. Everything lives in a THROW-AWAY copy
# (stack/data/ui_demo, its own sqlite registry): the project's own work/ folder and registry are never touched.
#   scripts/ui_demo.sh setup      train v1, run the normal weeks 121-124, start the page on http://127.0.0.1:8770/health
#   scripts/ui_demo.sh week 125   forecast + score ONE more week (125-128 carry the -30% demand drop), then refresh the page
#   scripts/ui_demo.sh stop       stop the page
# Data: work/new_weeks_121_128_demand_drop.csv (actual units, price, promo flag of weeks 121-128)
ROOT=$(cd "$(dirname "$0")/.." && pwd); D=$ROOT/stack/data/ui_demo; PY=${PY:-$ROOT/.venv/bin/python}; PORT=${PORT:-8770}
export MLFLOW_TRACKING_URI=sqlite:///$D/mlflow.db MLFLOW_DISABLE_AGENT_HINT=1
unset PUSHGATEWAY_URL

run_week() {   # $1 = week
  cd $D || exit 1; w=$1
  $PY - <<PYEOF
import pandas as pd
base = pd.read_csv("work/base.csv"); new = pd.read_csv("work/new_weeks.csv")
pd.concat([base, new[new.week < $w]]).to_csv("work/hist.csv", index=False)           # what is known BEFORE the week
pd.concat([base, new[new.week <= $w]]).to_csv("work/sales.csv", index=False)         # + the real sales of the week (the page reads this)
new[new.week == $w][["store_id","product_id","promo_flag","price"]].to_csv("work/plan.csv", index=False)
PYEOF
  echo "---- week $w"
  $PY -m inference.predict --plan work/plan.csv --week $w --data work/hist.csv 2>&1 | grep -E "^champion|drift check|SystemExit|Error"
  $PY -m monitoring.monitor --week $w --data work/sales.csv 2>&1 | grep -E "^week|^reference|EARLY|RETRAIN|OK -|  -|Error"
  curl -s -m 5 -X POST http://127.0.0.1:$PORT/api/reload > /dev/null 2>&1 || true      # let the page's forecast side see the new week
}

case "$1" in
setup)
  set -e
  "$0" stop > /dev/null 2>&1 || true
  rm -rf $D; mkdir -p $D/work
  for f in common features inference ingestion monitoring promotion serving training validation; do cp -r $ROOT/$f $D/; done
  cp $ROOT/work/sales.csv $D/work/base.csv; cp $ROOT/work/sales.csv $D/work/sales.csv
  cp $ROOT/work/new_weeks_121_128_demand_drop.csv $D/work/new_weeks.csv
  cd $D
  echo "== train v1 on weeks 1-120, freeze golden set, gate"
  $PY -m training.train_tracked --data work/base.csv 2>&1 | grep -E "registered" || true
  $PY -m promotion.golden --version v1 > /dev/null 2>&1
  $PY -m promotion.gate --golden v1 2>&1 | grep -E "decision"
  set +e
  for w in 121 122 123 124; do run_week $w; done
  cd $D; SALES_CSV=$D/work/sales.csv PORT=$PORT nohup $PY -m serving.app > server.log 2>&1 &
  echo $! > $D/server.pid; sleep 6
  echo; echo "Ready: http://127.0.0.1:$PORT/health  (healthy so far, weeks 121-124)."
  echo "Next: scripts/ui_demo.sh week 125   then 126, 127, 128  - refresh the page after each."
  ;;
week) run_week "$2" ;;
stop) [ -f $D/server.pid ] && kill $(cat $D/server.pid) 2>/dev/null && rm -f $D/server.pid && echo stopped || echo "not running" ;;
*) echo "usage: ui_demo.sh setup | week N | stop"; exit 1 ;;
esac
