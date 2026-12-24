# One place for the commands that CI and a person both run. Run from this folder.
PY ?= python
SUITES = validation.test_validate promotion.test_gate monitoring.test_monitor monitoring.test_drift monitoring.test_triage serving.test_app serving.test_health

.PHONY: data test
data:          ## regenerate the synthetic history and the frozen golden v1 (both deterministic); never overwrites an existing golden
	$(PY) -m ingestion.data_gen
	@test -f work/golden/golden_v1.csv || $(PY) -m promotion.golden --version v1

test: data     ## all five suites; stops at the first failing one
	@set -e; for s in $(SUITES); do echo "=== $$s"; MLFLOW_DISABLE_AGENT_HINT=1 $(PY) -m $$s; done; echo "ALL SUITES PASSED"
