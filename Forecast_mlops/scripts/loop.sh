#!/bin/bash
# One turn of the whole loop for one week, so nobody has to chain the steps by hand:
#   validate -> monitor last week (+ forecast next week) -> if the monitor recommends a retrain -> golden -> train -> gate.
# Env: WEEK (week to SCORE), SALES_CSV (history incl. that week's actuals), NEXT_PLAN (plan csv for WEEK+1, optional),
#      RETRAIN_COOLDOWN=4 (weeks: no new retrain until this many weeks after the last one; stops a retrain every week while drift lasts),
#      AUTO_RETRAIN=yes|no (default no: a retrain is only reported and waits for a person; `yes` runs it straight away).
# Exit: 0 = healthy or retrain done, 2 = retrain recommended and waiting for approval, 4 = retrain recommended but TRIAGE says hold
#       (bad data / local problem / unexplained: a person must look), other = failure.
set -u
PY=${PY:-python}; : "${WEEK:?set WEEK}"; : "${SALES_CSV:?set SALES_CSV}"
HERE=$(cd "$(dirname "$0")" && pwd)
echo "== 1. validate"
$PY -m validation.validate "$SALES_CSV" || { echo "validation failed - stopping, nothing is forecast or trained"; exit 1; }
echo "== 2. score week $WEEK, check drift, forecast week $((WEEK + 1))"
rc=0; "$HERE/weekly.sh" || rc=$?
if [ $rc -eq 0 ]; then echo "loop: healthy, keep the champion"; exit 0; fi
if [ $rc -ne 2 ]; then echo "loop: failed ($rc)"; exit $rc; fi
echo "== 2b. triage: is the bad accuracy a real, broad change in clean data?"
tri=0; $PY -m monitoring.triage --week "$WEEK" --data "$SALES_CSV" || tri=$?
if [ $tri -ne 0 ]; then
  [ $tri -eq 4 ] && { echo "loop: retrain NOT started - triage says hold (report: work/triage/week_$WEEK.json)"; exit 4; }
  echo "loop: triage failed ($tri)"; exit $tri
fi
if [ "${AUTO_RETRAIN:-no}" != "yes" ]; then
  echo "loop: RETRAIN RECOMMENDED - waiting for approval (re-run with AUTO_RETRAIN=yes, or run scripts/retrain.sh)"; exit 2
fi
COOL=${RETRAIN_COOLDOWN:-4}
since=$($PY - <<PYEOF
from promotion.golden import GOLDEN_DIR, golden_meta
import glob, re
last = [golden_meta(re.search(r"golden_(v\\d+)", p).group(1)) for p in glob.glob(str(GOLDEN_DIR / "golden_v*.json"))]
w = [m["weeks"][1] for m in last if m.get("source") == "data"]      # retrain golden sets are built from data (the seed one is not)
print($WEEK - max(w) if w else 999)
PYEOF
)
if [ "$since" -lt "$COOL" ]; then
  echo "loop: retrain recommended, but the last one was $since week(s) ago (cooldown $COOL) - keeping the champion, still watching"; exit 0
fi
echo "== 3. retrain (approved): golden -> train challenger -> gate"
"$HERE/retrain.sh" || { echo "loop: retrain step failed"; exit 1; }
echo "loop: retrain finished; the next turn forecasts with whichever model is champion now"
