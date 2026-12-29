# One place for the commands that CI and a person both run. Run from this folder.
PY ?= python
SUITES = validation.test_validate promotion.test_gate monitoring.test_monitor monitoring.test_drift monitoring.test_triage serving.test_app serving.test_health

.PHONY: data m5-data test test-data
TEST_FIXTURES = $(CURDIR)/work/test_fixtures
TEST_GOLDEN_DIR = $(TEST_FIXTURES)/golden
TEST_SALES = $(TEST_FIXTURES)/sales.csv
data: m5-data  ## download M5 from Kaggle and prepare the canonical work/sales.csv

m5-data:
	$(PY) -m ingestion.download_m5
	$(PY) -m ingestion.prepare_m5

test-data:     ## generate isolated synthetic fixtures; never overwrite the active M5 work/sales.csv
	@mkdir -p $(TEST_FIXTURES) $(TEST_GOLDEN_DIR)
	@$(PY) -c "from ingestion.data_gen import make_sales; make_sales().to_csv('$(TEST_SALES)', index=False)"
	@test -f $(TEST_GOLDEN_DIR)/golden_v1.csv || MLOPS_GOLDEN_DIR=$(TEST_GOLDEN_DIR) $(PY) -m promotion.golden --data $(TEST_SALES) --version v1

test: test-data ## all test suites; stops at the first failing one
	@set -e; for s in $(SUITES); do echo "=== $$s"; MLOPS_GOLDEN_DIR=$(TEST_GOLDEN_DIR) MLOPS_TEST_SALES=$(TEST_SALES) MLFLOW_DISABLE_AGENT_HINT=1 $(PY) -m $$s; done; echo "ALL SUITES PASSED"
