#!/bin/bash
# Retrain after drift: freeze the newest real weeks as the next golden version, train a challenger on the weeks before them,
# run the gate. The gate promotes only if every rule passes. Env: SALES_CSV; optional GOLDEN_WEEKS=4 VAL_WEEKS=2 TEST_WEEKS=2 TRAIN_WEEKS=<rolling window, default all history>.
set -eu
PY=${PY:-python}; : "${SALES_CSV:?set SALES_CSV}"
G=${GOLDEN_WEEKS:-4}; V=${VAL_WEEKS:-2}; T=${TEST_WEEKS:-2}
WIN=""; [ -n "${TRAIN_WEEKS:-}" ] && WIN="--train-weeks $TRAIN_WEEKS"
NEXT=$($PY -c "from promotion.golden import latest_version; print('v%d' % (int(latest_version()[1:]) + 1))")
echo "== golden $NEXT = newest $G weeks of $SALES_CSV"
$PY -m promotion.golden --version $NEXT --data "$SALES_CSV" --from-data --last-weeks $G
echo "== train challenger (validation $V wk, test $T wk), holding out golden $NEXT"
$PY -m training.train_tracked --data "$SALES_CSV" --val-weeks $V --test-weeks $T --golden $NEXT
echo "== gate"
$PY -m promotion.gate --golden $NEXT --data "$SALES_CSV"
