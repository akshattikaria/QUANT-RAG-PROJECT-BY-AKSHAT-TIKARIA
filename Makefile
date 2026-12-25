.DEFAULT_GOAL := help

UV ?= uv
PYTHON ?= python3
ARGS ?= --help
# Local only by default; set API_HOST=0.0.0.0 to accept other devices.
API_HOST ?= 127.0.0.1
SANDBOX_IMAGE ?= quant-rag-sandbox:local

.PHONY: help sync run test check sast sandbox test-docker test-live clean api api-image frontend-install frontend-dev frontend-check frontend-build eval-check eval-live eval-report demo-files demo

help:
	@printf '%s\n' \
	  'make sync         Install the locked runtime and development dependencies' \
	  'make run          Show CLI help; pass ARGS="ingest", "index", or "demo"' \
	  'make api          Serve FastAPI on port 9000' \
	  'make api-image    Build the Cloud Run backend container' \
	  'make frontend-install  Install the locked frontend dependencies' \
	  'make frontend-dev      Serve the Next.js UI on port 3000' \
	  'make frontend-check    Check frontend lint, types, and tests' \
	  'make frontend-build    Build the Vercel-ready frontend' \
	  'make demo         Build the public browser demo into frontend/out' \
	  'make test         Run tests without Docker, Yahoo Finance, or API keys' \
	  'make check        Check lint, formatting, and types' \
	  'make sast         Scan production Python code with Bandit' \
	  'make sandbox      Build the Docker sandbox image' \
	  'make test-docker  Run integration tests against the sandbox image' \
	  'make test-live    Run opt-in tests requiring Yahoo Finance network access' \
	  'make eval-check   Check eval answers, search, and cost without calling Gemini' \
	  'make eval-live    Run the accuracy eval; uses Gemini quota, needs CONFIRM=yes' \
	  'make eval-report  Summarize recorded eval runs' \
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
	$(UV) run --locked mypy api.py api_config.py agent.py code_policy.py config.py data_ingestion.py main.py retriever.py reviewer.py sandbox.py sandbox_worker.py yfinance_cache.py uploads.py column_types.py scripts/clean.py evals demo

# Discover every root application module, plus production helpers recursively.
# Test fixtures, dependencies, frontend code, and work artifacts are not targets.
sast:
	$(UV) run --locked bandit -r $(wildcard *.py) scripts demo

api:
	$(UV) run --locked uvicorn api:app --host $(API_HOST) --port 9000 --no-access-log

api-image:
	docker build -f Dockerfile -t quant-rag-api:local .

frontend-install:
	npm --prefix frontend ci

frontend-dev:
	npm --prefix frontend run dev

frontend-check:
	npm --prefix frontend run lint
	npm --prefix frontend run typecheck
	npm --prefix frontend test

frontend-build:
	npm --prefix frontend run build

# The demo runs these exact Python files in the visitor's browser. No key is involved.
demo-files:
	rm -rf frontend/public/demo
	mkdir -p frontend/public/demo
	cp agent.py reviewer.py retriever.py code_policy.py sandbox.py sandbox_worker.py demo/browser_agent.py demo/worker.js demo/examples.json frontend/public/demo/
	cp -R demo/datasets demo/data docs/video/quant-rag-demo.mp4 frontend/public/demo/

demo: demo-files
	QUANT_RAG_DEMO=1 npm --prefix frontend run build

sandbox:
	docker build -f Dockerfile.sandbox -t $(SANDBOX_IMAGE) .

test-docker:
	QUANT_RAG_RUN_DOCKER_TESTS=1 $(UV) run --locked pytest -m docker

test-live:
	QUANT_RAG_RUN_LIVE_TESTS=1 $(UV) run --locked pytest -m live

eval-check:
	$(UV) run --locked python -m evals.run check
	$(UV) run --locked python -m evals.run retrieval
	$(UV) run --locked python -m evals.run estimate

eval-live:
	$(UV) run --locked python -m evals.run live $(if $(filter yes,$(CONFIRM)),--confirm-spend) $(EVAL_ARGS)

eval-report:
	$(UV) run --locked python -m evals.run report $(EVAL_ARGS)

clean:
	$(PYTHON) scripts/clean.py
