#!/bin/bash
# The weekly loop. Env: WEEK (forecast week to SCORE), NEXT_PLAN (csv for the next week), SALES_CSV (history incl. actuals of WEEK).
# Registry/metrics come from MLFLOW_TRACKING_URI / PUSHGATEWAY_URL. Exit code 2 = the monitor recommends a retrain (not a failure).
set -u
PY=${PY:-python}; : "${WEEK:?set WEEK}"; : "${SALES_CSV:?set SALES_CSV}"
$PY -m monitoring.monitor --week "$WEEK" --data "$SALES_CSV"; rc=$?
if [ $rc -ne 0 ] && [ $rc -ne 2 ]; then echo "monitor failed ($rc)"; exit $rc; fi
if [ -n "${NEXT_PLAN:-}" ]; then
  $PY -m inference.predict --plan "$NEXT_PLAN" --week $((WEEK + 1)) --data "$SALES_CSV" || exit $?
fi
exit $rc
