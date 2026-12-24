# Validation history

A log of checks made while earlier versions were built. Test counts and results here are out
of date. For current accuracy, see the [README](../README.md#how-accurate-is-it).

## Independent quantitative reviewer

Every generated candidate now passes through a distinct Reviewer Agent before
REPL execution. Rejections return bounded quantitative critiques to the writer;
review failures stop execution. Successful answers and failed analyses retain
attempt-by-attempt review records tied to the exact program SHA-256.

Completed locally on Python 3.12.14, uv 0.13.9, and Node.js 24.22.3:

- `make check` passed Ruff lint/format and Mypy for 13 application files.
  `make test` passed **358 tests**; `uv lock --check` passed.
- Reviewer protocol tests cover all finding categories, fresh role/context,
  malformed or contradictory decisions, duplicate fields, non-finite values,
  size bounds, and sanitized provider failures. Agent tests verify rejection
  before execution, bounded rewrite attempts, exact-code approval, approval again
  after runtime repair, and failure audits. API tests validate success/failure
  audit schemas and use real Parquet/FAISS/subprocess flows with scripted models.
- All **38 frontend tests**, ESLint, TypeScript checks, and the production Next.js
  build passed. Tests cover bounded audit contracts, code-hash mismatch rejection,
  safe error-audit forwarding, collapsed panels, and HTML escaping of critiques.
- Headless Chromium exercised the compiled frontend and actual FastAPI service
  against an uploaded three-row synthetic CSV. The scripted reviewer rejected an
  incorrect two-row window, the writer revised it, and the approved script alone
  ran in a real REPL subprocess, returning **600**. The execution trace contained
  exactly the SHA-256 of the final approved script.
- The same browser flow rejected all three candidates using future values and
  displayed their lookahead-bias critiques without another execution. A simulated
  reviewer outage likewise produced a visible error audit and no execution, with
  no raw provider diagnostic exposed. Code and review panels were initially
  collapsed; expanded mobile screenshots were inspected with no horizontal
  overflow or browser runtime errors.

These checks verify the review protocol and orchestration using scripted model
responses; they do not benchmark a live Gemini reviewer's financial judgments.
No real Gemini calls were made, and live Yahoo validation remains waived. AI
review is an additional assessment, not a proof of numerical correctness.

## API, search interface, and custom uploads

The current migration adds an authenticated asynchronous FastAPI service and an
independent Next.js frontend. The main interface presents a search question and
numerical answer; Python is hidden under **View Code**. CSV/Excel imports produce
typed Parquet and a combined FAISS index using immutable workspace versions.
Uploads are capped at 4 MiB to fit the Vercel proxy request limit.

Validated on Linux with Python 3.12.14, uv 0.13.9, and Node.js 24.22.3:

- `make check` passed Ruff lint/format checks and Mypy for 12 application files.
  `uv lock --check` and `uv pip check` passed.
- `make test` passed **292 tests**, including authenticated API operations,
  multipart/body limits, shared admission control, cancellation/deadline handling,
  real subprocess error repair, and CSV/XLSX/XLS parsing and publication.
  Blank trailing Excel cells retain their null values. Failed imports leave the
  previous immutable data/index snapshot intact.
- Frontend lint and TypeScript checks passed; **29 frontend tests** passed.
  `npm run build` produced the production Next.js application. Origin regression
  tests cover Next's internal bind address differing from the browser's Host.
- Headless Chromium exercised the production frontend and real FastAPI service:
  authenticated CSV upload, Parquet conversion, FAISS indexing, a scripted model's
  intentional KeyError, successful repair in a real Python REPL subprocess, and
  the correct numerical result **600**. The code was initially collapsed and
  expanded under **View Code**. Desktop and 390-pixel mobile screenshots were
  inspected; mobile had no horizontal overflow and no browser runtime errors.
- A second browser check dragged a legacy Excel fixture onto the mobile upload
  component, verified its stored-values notice, and obtained the correct result
  **6** through the same repair loop. Both uploaded datasets remained indexed.
- The rebuilt API image started as UID **10001** on an alternate Cloud Run
  `PORT=9090`. Its health check, unauthorized-request rejection, authenticated
  OpenAPI schema, CSV upload, and indexed dataset catalog passed without provider
  credentials. The image uses Python 3.12.16; a temporary BuildKit secret supplied
  the cloud proxy CA for installation, with no certificate committed or baked in.
- The local Docker sandbox recheck hit its 30-second wall-clock deadline while
  this cloud's rootless `vfs` driver was creating the container. No successful
  local Docker execution is claimed for this revision; its timeout and resource
  limits remain unchanged. The separate GitHub Actions sandbox job builds the
  worker and runs all four Docker integration tests on its Docker runner.

The browser checks used explicitly synthetic test files and scripted model output;
the API, upload storage, FAISS retrieval, and REPL execution were real. Live Yahoo
validation remains waived, and no real Gemini API call or cloud deployment is
claimed. Production data and credentials are not part of this commit. The suite
reports upstream LangChain Community and OpenTelemetry deprecation warnings.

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
