.DEFAULT_GOAL := help

UV ?= uv
PYTHON ?= python3
ARGS ?= --help
SANDBOX_IMAGE ?= quant-rag-sandbox:local

.PHONY: help sync run test check sandbox test-docker test-live clean

help:
	@printf '%s\n' \
	  'make sync         Install the locked runtime and development dependencies' \
	  'make run          Show CLI help; pass ARGS="ingest", "index", or "demo"' \
	  'make test         Run tests without Docker, Yahoo Finance, or API keys' \
	  'make check        Check lint, formatting, and types' \
	  'make sandbox      Build the Docker sandbox image' \
	  'make test-docker  Run integration tests against the sandbox image' \
	  'make test-live    Run opt-in tests requiring Yahoo Finance network access' \
	  'make clean        Remove generated caches and build/coverage artifacts'

sync:
	$(UV) sync --locked

run:
	$(UV) run --locked python main.py $(ARGS)

test:
	$(UV) run --locked pytest -m 'not docker and not live'

check:
	$(UV) run --locked ruff check .
	$(UV) run --locked ruff format --check .
	$(UV) run --locked mypy agent.py config.py data_ingestion.py main.py retriever.py sandbox.py sandbox_worker.py yfinance_cache.py scripts/clean.py

sandbox:
	docker build -f Dockerfile.sandbox -t $(SANDBOX_IMAGE) .

test-docker:
	QUANT_RAG_RUN_DOCKER_TESTS=1 $(UV) run --locked pytest -m docker

test-live:
	QUANT_RAG_RUN_LIVE_TESTS=1 $(UV) run --locked pytest -m live

clean:
	$(PYTHON) scripts/clean.py
