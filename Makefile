.PHONY: setup ingest ask serve eval test lint

ifeq ($(OS),Windows_NT)
  PYTHON ?= py -3.12
  VENV_BIN := .venv/Scripts
else
  PYTHON ?= python3.12
  VENV_BIN := .venv/bin
endif

setup:
	$(PYTHON) -m venv .venv && $(VENV_BIN)/pip install -r requirements.txt && $(VENV_BIN)/pip install -e ".[dev]"

ingest:
	$(VENV_BIN)/lodestar ingest data/

ask:
	$(VENV_BIN)/lodestar ask "$(QUERY)" --trace

serve:
	$(VENV_BIN)/lodestar serve

eval:
	$(VENV_BIN)/lodestar eval

test:
	$(VENV_BIN)/pytest --cov=lodestar.retrieval --cov=lodestar.tools --cov=lodestar.coordinator --cov=lodestar.ingestion --cov-fail-under=80

lint:
	$(VENV_BIN)/ruff format --check src tests evals bench && $(VENV_BIN)/ruff check src tests evals bench && $(VENV_BIN)/mypy src && $(VENV_BIN)/lint-imports
