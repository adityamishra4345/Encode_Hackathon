PYTHON ?= python3

.PHONY: reproduce install-bridge test build

reproduce:
	npm ci
	$(PYTHON) -m pip install -r bridge/requirements.txt
	@if [ -f ../ml/run.py ]; then $(PYTHON) ../ml/run.py; fi
	@if [ -f ../auditor/run.py ]; then $(PYTHON) ../auditor/run.py; fi
	npm run build
	LLM_MODE=replay npm run backtest:replay

install-bridge:
	$(PYTHON) -m pip install -r bridge/requirements.txt

build:
	npm run build

test:
	npm test