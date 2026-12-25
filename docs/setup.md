# Set up and run

Every install option, command and setting. For the shortest path, see the
[README](../README.md#run-it-yourself).

## Web application

Install Node.js 24, [uv](https://docs.astral.sh/uv/getting-started/installation/),
Python 3.12, and `make`. Configure the services, then either upload your own
financial file or prepare Yahoo Finance data using the command-line setup below:

```sh
make sync
make frontend-install
# If these files do not exist yet:
cp .env.example .env
cp frontend/.env.example frontend/.env.local
```

Set `GOOGLE_API_KEY` and a randomly generated `API_TOKEN` of at least 32 characters
in the root `.env`. Put the same `API_TOKEN` and
`API_BASE_URL=http://127.0.0.1:9000` in `frontend/.env.local`. Generate a token with
`openssl rand -hex 32`; keep its output private. Backend credentials are used only
by the Next.js server and must never use a `NEXT_PUBLIC_` prefix.

Run each service in its own terminal:

```sh
make api           # FastAPI on port 9000
make frontend-dev  # Next.js on port 3000
```

Both commands accept connections from this computer only. `make api API_HOST=0.0.0.0`
opens the API to your network.

The main page works like a search engine: ask a financial question and read the
numerical answer prominently below it. Generated Python stays collapsed under
**View Code**; source details are also optional. Drag a financial CSV or Excel
file onto the upload area, or use its file picker, to make your data searchable.
The page shows upload and calculation errors instead of inventing answers.
With the optional reviewer turned on, expand **Reviewer Critique** to inspect the verdict
and findings for each candidate, including rejected versions that never reached the REPL.
The frontend also needs `FRONTEND_USERNAME` and a strong `FRONTEND_PASSWORD` of at
least 16 characters for production; its HTTP Basic authentication protects both
the page and its API proxy. Unconfigured authentication is allowed only in local
Next.js development mode. Production requires HTTPS.

For trusted local testing without Docker, set both `USE_DOCKER_SANDBOX=False`
and `API_ALLOW_SUBPROCESS=true` in the backend environment. The second flag is
an explicit API opt-in: subprocess execution has the host's filesystem and
network access. It is unsuitable for untrusted users. Cloud Run does not provide
a nested Docker daemon; its supported setup here is a **trusted single-tenant
workspace** using this explicit subprocess mode, not a public code-execution
service. The deployment guide describes this boundary and alternatives.

## Quick start: Apple Silicon macOS or Linux

Install [uv](https://docs.astral.sh/uv/getting-started/installation/)
(**0.13.9**, the version used in CI), `make`, and a running Docker Engine or Docker
Desktop. The project selects Python **3.12**; uv can install it for you. The pinned
native wheels require macOS **14 or newer on Apple Silicon** (**15 or newer on Intel**). On Apple Silicon,
use native ARM64 Python and Docker Desktop; no Rosetta or Intel-only FAISS build is
required. The Dockerfile uses a multi-architecture Python base image. All host
paths use `pathlib`. Generated scripts use the worker-provided `DATA_DIR` Path,
which points to `/data` in Docker or a temporary snapshot directory in local mode.

```sh
git clone https://github.com/akshattikaria/QUANT-RAG-PROJECT-BY-AKSHAT-TIKARIA.git
cd QUANT-RAG-PROJECT-BY-AKSHAT-TIKARIA
uv python install 3.12
make sync
make sandbox
cp .env.example .env
make run ARGS='ingest'
make run ARGS='index'
make run ARGS='demo'
make run ARGS='demo --repair'
```

`make sync` runs `uv sync --locked`, creating `.venv` with the locked application
and development dependencies. Commands run through `uv run --locked`; activating
the environment is unnecessary. For application-only installation, use
`uv sync --locked --no-dev` and `uv run --locked --no-dev python main.py ...`.

`demo` requires authentic downloaded Parquet files and the configured execution backend. Only the
AI responses are scripted. If `USE_AI_REVIEWER` is on, the reviewer's approval is scripted
too and labeled as such. `--repair` deliberately generates a nonexistent
column, receives `KeyError`, then runs the corrected program. It independently
checks the resulting 30-observation mean using `math.fsum`. Neither command
needs an API key, contacts Gemini, or substitutes mock market data.

### Local testing without Docker

Set this flag in `.env`:

```dotenv
USE_DOCKER_SANDBOX=False
```

Both `ask` and `demo` then use a fresh lightweight Python subprocess running the
same LangChain REPL worker. Docker is not required, inspected, started, or used
for cleanup in this mode. Run `make sync` as usual; you can skip `make sandbox`.
The agent's result validation and self-repair loop are the same for both backends.

Subprocess mode is for **trusted local testing**. It runs with your user account's
filesystem and network access, without Docker's CPU/memory quotas or isolation.
The child gets a minimal environment without forwarded API keys, a private working
directory, hash-checked input snapshots, one numerical-library thread, bounded
output, and a wall-clock timeout. The AST gate also restricts accepted scripts,
but these controls are not an operating-system security boundary: a policy bypass
or library vulnerability could expose host files and network access.
`USE_DOCKER_SANDBOX=True`
remains the default for generated code you do not trust. A Docker failure never
automatically switches to local execution.

For arbitrary questions, put your own `GOOGLE_API_KEY` in your local `.env`, then:

```sh
make run ARGS='ask "What is the 30-day moving average of AAPL?"'
make run ARGS='ask "Compare the annualized daily return volatility of AAPL and MSFT."'
```

Do not paste keys into code or commit `.env`. Exported environment variables take
precedence over `.env`. `GEMINI_MODEL` defaults to `gemini-3.5-flash-lite` and can be
changed to a model available to your account. No real Gemini credentials or API
calls are used by the automated tests. Output JSON goes to stdout; logs go to stderr.

## Updating an older copy

Run `make sync` to update an existing `.venv` from `uv.lock`; the four former
requirements files are replaced by `pyproject.toml` and the generated lockfile.
Rebuild with `make sandbox` when using Docker, then rerun
`make run ARGS='ingest'` and `make run ARGS='index'`. Version-1 CSV manifests and
old vector indexes are rejected with migration instructions. Existing CSV files
are not deleted or silently converted; the new manifest references only typed
Parquet files. If Yahoo is unavailable, ingestion still fails rather than inventing
data or treating old CSVs as a successful migration.

## Tests and checks

```sh
make sync
make check
make sast
make test
make sandbox
make test-docker
make frontend-install
make frontend-check
make frontend-build
# Opt-in: requires Yahoo Finance access and the built Docker sandbox image.
make test-live
```

| Command | Purpose |
| --- | --- |
| `make run` | Show CLI help; pass a subcommand with `ARGS='...'` |
| `make api` | Start FastAPI on port 9000 |
| `make api-image` | Build the Cloud Run backend container |
| `make frontend-install` | Install the frontend’s locked npm dependencies |
| `make frontend-dev` | Start the Next.js development server on port 3000 |
| `make frontend-check` | Run frontend lint, TypeScript, and unit checks |
| `make frontend-build` | Build the production Next.js application |
| `make sync` | Install the locked application and development dependencies |
| `make check` | Run Ruff lint/format checks and Mypy |
| `make sast` | Scan production Python modules and helpers with Bandit |
| `make test` | Run tests that do not need Docker or live Yahoo access |
| `make sandbox` | Build `quant-rag-sandbox:local` |
| `make test-docker` | Run the opt-in Docker integration tests |
| `make test-live` | Run the opt-in real-data pipeline test |
| `make clean` | Remove generated Python, test, lint, type-check and build caches |
| `make help` | List available commands |

`make clean` preserves `.venv`, `.env`, financial data, vector indexes, the SQLite
HTTP cache, `.workspace/`, `node_modules/`, and `work/`. It does not uninstall
dependencies or erase acquired or uploaded data.

Cache tests use a local HTTP server and real SQLite/curl requests to check cache
persistence, expiry, query separation, and bypass behavior without accessing Yahoo.
Subprocess tests exercise actual child processes, including error recovery and
timeouts, without Docker. Unit tests use small explicitly synthetic fixtures to exercise validation and
failure boundaries. They do not populate production `data/`. Docker tests run
real REPL processes and check timeouts, output exhaustion, permissions, isolation,
and error capture. The opt-in live pipeline test downloads actual Yahoo Finance
data and uses only scripted LLM responses. Live external-service tests are kept
out of default CI. CI uses the same locked `uv` and Make commands for Python 3.12
Linux/macOS checks and Linux Docker tests, a separate Bandit SAST job, the API
container startup check, and the frontend’s locked npm checks and production
build. Bandit is a locked development dependency; the scan covers root production
Python modules and `scripts/`. Intentional execution and process-launch sites
have narrowly scoped, documented suppressions rather than global rule skips.
Static-policy tests cover bypass attempts and rejection before process startup;
an agent integration test verifies safe repair after rejection. API tests inject
controlled services/model responses; they
do not require a real Gemini key or replace production market data.

`pyproject.toml` is the sole Python dependency manifest: application dependencies live in
`project.dependencies`, development tools in the `dev` dependency group, and the
minimal REPL dependencies in the `sandbox` group. `uv.lock` records the resolved
versions for all groups. The Docker build installs only the sandbox group with
`uv sync --locked --only-group sandbox`, keeping host-only services out of the
worker image. The API `Dockerfile` installs the locked runtime without development
tools. `frontend/package.json` and `frontend/package-lock.json` independently
manage JavaScript dependencies for Vercel. Edit `pyproject.toml`, run `uv lock`, and commit both files when
changing dependencies; routine installation and CI use `--locked` to reject an
out-of-date lockfile. No requirements export is needed.

## Operations and troubleshooting

Set `USE_DOCKER_SANDBOX` (`True` by default), `QUANT_RAG_MAX_ATTEMPTS` (1–10, default 3),
`QUANT_RAG_TIMEOUT_SECONDS` (1–300, default 30), and
`QUANT_RAG_SANDBOX_IMAGE` in `.env`. The model has a 60-second request timeout and
two transport retries. `USE_AI_REVIEWER` (`False` by default) adds a
[second AI review](how-it-works.md#optional-review-before-execution) with a separate client
and the same limits; `GEMINI_REVIEWER_MODEL` optionally selects its model. A bounded repair loop cannot
fix unavailable infrastructure.

Set `QUANT_RAG_DATA_DIR` and `QUANT_RAG_INDEX_DIR` to override `data/` and
`vector_store/`; absolute paths are supported and relative paths resolve from the
project root. Web startup never downloads financial data. Publish a complete,
matching Yahoo data/index snapshot or upload a financial file before analysis.
`QUANT_RAG_WORKSPACE_DIR` controls the writable upload store, while
`API_UPLOADS_ENABLED=false` disables new uploads.

If ingestion fails, check Yahoo access and rate limits; no stale or fabricated
fallback data is substituted. Restricted networks must permit yfinance's Yahoo
Finance query and consent endpoints. Gemini requests additionally require Google
API access for live CLI/API analyses. Never disable TLS certificate verification. Corporate
or cloud build proxies may require their CA bundle mounted as a BuildKit secret;
keep that session certificate out of repository files and image layers.

If ingestion is interrupted during publication, rerun ingestion before indexing.
After a crash, remove `data/.ingestion.lock` only after confirming no ingestion is
running. A stale index or a data change during generation fails safely: refresh
and rebuild before retrying. Logs intentionally avoid printing API credentials.

Checks from earlier versions are in the [validation history](validation-history.md).
