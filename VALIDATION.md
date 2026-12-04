# Validation record

## Unified dependency workflow

`pyproject.toml` now declares application dependencies and the `dev` and `sandbox`
dependency groups. The generated `uv.lock` replaces the former pip-freeze file;
all four requirements files are retired. `make sync` installs locked dependencies,
`make check` runs the static checks, and `make test` selects the tests that do not
require Docker or live Yahoo access. `make run ARGS='...'` executes the CLI in the
managed environment. CI uses these commands on Python 3.12 Linux/macOS, with a
separate Linux Docker job. The sandbox image installs only its dependency group
from the same manifest and lockfile.

Validated locally with uv 0.13.9 and host Python 3.12.14 on Linux:

- `make sync`, `uv lock --check`, `uv sync --locked --check`, and `uv pip check`
  passed. All original direct dependency pins are retained; the new lock resolves
  98 packages across the application and dependency groups.
- `make check` passed Ruff lint/format checks and Mypy for the eight application
  modules plus the cleanup helper.
- `make test` passed **201 tests**; `make test-docker` passed **4 tests** against
  the rebuilt image, which installs 55 worker dependencies from the same lock.
- `make run` and `make run ARGS='ask --help'` displayed CLI help successfully.
  The updated legacy-manifest migration message passed its focused test.
- `make clean` ran successfully. Isolated cleanup fixtures verified idempotence,
  paths with spaces, and preservation of configuration, data, environments,
  SQLite caches, work files, and symlink targets.
- Offline locked install dry runs selected dependencies for macOS 14 ARM64 and
  macOS 15 Intel. Actual macOS execution was not performed in this Linux session;
  CI targets macOS 15 to satisfy FAISS's Intel wheel minimum.
- Workflow YAML and manifest parsing, requirements-file removal, and
  `git diff --check` passed.

The initial Docker build encountered the cloud proxy's certificate trust error.
The successful build used a temporary Dockerfile with the cloud's combined CA
bundle mounted as a BuildKit secret for `uv sync`. TLS verification remained
enabled; no certificate or environment-specific trust setting was committed.
The suite reports an upstream `langchain-community` deprecation warning.

The first GitHub Actions run passed Linux quality checks and Docker integration.
Its macOS 15 ARM64 run exposed duplicate process-group signalling during local
worker cleanup: a second signal can encounter a zombie-only group and return
`PermissionError`. Cleanup now records its first successful signal, preserving
timeout/error cleanup and genuine permission failures while avoiding a duplicate
signal. A real-worker regression reproduces that second-signal failure; the
existing descendant-liveness test remains enabled on macOS.

## Configurable execution backend

`USE_DOCKER_SANDBOX` defaults to `True`. Setting it to `False` in `.env` selects
`SubprocessSandbox` for both `ask` and `demo`, without checking, starting, or
cleaning up Docker. Each attempt runs the shared LangChain REPL worker in a fresh
`sys.executable -I -B` child. The agent's `DATA_DIR` interface and structured error
repair work with both backends. Invalid flag values fail instead of silently
selecting a less isolated mode; Docker errors never trigger automatic fallback.

The subprocess tests execute actual Python workers against synthetic typed
Parquet fixtures. They verify numerical output, SyntaxError/KeyError/SystemExit
capture, fresh namespaces, environment filtering, source-hash checks, timeout,
both worker and raw-output limits, invalid protocol detection, and POSIX child
process cleanup. An agent integration test repairs a real KeyError while Docker
helpers are forbidden. Local mode is for trusted testing and does not isolate
host filesystem/network permissions or enforce Docker's memory quota.

## SQLite cache and Parquet migration

The current implementation uses a shared curl-compatible yfinance session backed
by requests-cache SQLite storage and JSON response serialization. Financial
files use typed PyArrow Parquet with Zstandard compression. Retrieval checks
manifest version 2 against actual Parquet footer types, nullability, row counts,
and SHA-256s. The agent, demo, sandbox allowlist, tests, and sandbox image use
Parquet throughout.

Completed locally on Python 3.12.14 / Linux:

- **201 non-Docker tests passed**, with four Docker integration tests and one live test
  excluded from that run. This includes **23 cache tests** using the
  real curl transport and SQLite backend against a local HTTP server.
- Ruff lint and formatting checks pass.
- Mypy passes for all eight application modules.
- Dependency compatibility check (`python -m pip check`) passes.
- The sandbox image rebuilt with PyArrow 24.0.0 and passed all four real Docker
  integration tests, covering Parquet reads and calculations, captured Python
  errors, permissions, no network, bounded output, timeout, and cleanup.
- PyArrow 24.0.0 has a verified Python 3.12 Apple Silicon wheel. Actual execution
  on macOS was not performed in this Linux environment.

The unit suite includes explicit synthetic fixtures solely for testing. Local
HTTP-server cache tests use the real curl transport and SQLite database to check
persistent hits, expiry, query separation, and failures that must bypass cache.
The installed yfinance accepts the adapter without monkeypatching its internals.
No real credentials are used; model responses are scripted in agent tests.

## Live-data validation

Live Yahoo Finance validation remains skipped at the user's explicit direction.
Earlier real requests exhausted the bounded retries and failed with cloud proxy
`CONNECT tunnel failed, response 403`. The environment service confirmed:

> The published configuration does not allow this network access.

No authentic data files were downloaded and no complete real-market pipeline
run is claimed. Production `data/` contains acquisition instructions only. Cache
fixtures never substitute for authentic financial data in production ingestion.

On a machine with Yahoo access, run `make sync`, rebuild with `make sandbox`
if using Docker, and run:

```sh
make run ARGS='ingest'
make run ARGS='index'
make run ARGS='demo'
make run ARGS='demo --repair'
# The opt-in integration test requires the built Docker sandbox image.
make test-live
```

The live test verifies all three mature default tickers have at least 200
observations spanning at least 330 calendar days, checks manifest/schema agreement,
and compares normal and repaired sandbox results with an independent calculation.
Existing CSV manifests and old indexes require regeneration. Existing user CSVs
are preserved; they are never silently treated as typed Parquet data.

The user waived live-data validation as a publication prerequisite. Prior source
commits were published to main; this migration retains the same explicit limitation.
