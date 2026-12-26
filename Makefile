PYTHON ?= python
PIP ?= pip

.PHONY: setup test collect-universe collect-board-map collect-board-index collect-iwencai collect-valuation collect-hot collect-history collect-leaders collect-limitup clean help

help:
	@echo "Available commands:"
	@echo "  setup               Install dependencies"
	@echo "  test                Run unit tests"
	@echo "  collect-universe    Collect THS board catalogue"
	@echo "  collect-board-map   Collect THS board index code map"
	@echo "  collect-board-index Collect THS board index daily history"
	@echo "  collect-iwencai     Collect THS iwencai official valuation history"
	@echo "  collect-valuation   Collect THS board valuation snapshot"
	@echo "  collect-hot         Collect daily hot sectors analysis"
	@echo "  collect-history     Collect recent THS board daily history"
	@echo "  collect-leaders     Collect THS leader financial history"
	@echo "  collect-limitup     Collect previous trading day limit-up pool"
	@echo "  clean               Clean generated files"

setup:
	$(PIP) install -r requirements.txt

test:
	$(PYTHON) -m pytest -v

collect-universe:
	$(PYTHON) scripts/valuation/collect_board_universe.py

collect-board-map:
	$(PYTHON) scripts/valuation/collect_board_code_map.py

collect-board-index:
	$(PYTHON) scripts/valuation/collect_board_index_history.py

collect-iwencai:
	$(PYTHON) scripts/valuation/collect_iwencai_valuations.py

collect-valuation:
	$(PYTHON) scripts/valuation/collect_valuation.py

collect-hot:
	$(PYTHON) scripts/valuation/collect_hot_sectors.py

collect-history:
	$(PYTHON) scripts/valuation/collect_ths_board_history.py

collect-leaders:
	$(PYTHON) scripts/valuation/collect_leader_financial_history.py

collect-limitup:
	$(PYTHON) scripts/limitup/collect_limit_up.py

clean:
	find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete 2>/dev/null || true
	find . -type d -name ".pytest_cache" -exec rm -rf {} + 2>/dev/null || true
