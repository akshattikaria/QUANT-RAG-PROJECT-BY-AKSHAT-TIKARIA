# Quant-RAG

Quant-RAG retrieves financial dataset **schemas**, asks Gemini to write a Pandas/NumPy
calculation, executes it through LangChain's `PythonREPLTool` inside a disposable
Docker container by default, and returns the calculated JSON value with its code and data
provenance. A distinct **Reviewer Agent** checks each candidate for quantitative
logic flaws before execution. Reviewer critiques, Python errors, and invalid
output feed a bounded rewrite loop.

The application has two independently deployable services: a **FastAPI backend**
in `api.py` and a **Next.js / React / Tailwind frontend** in `frontend/`. The CLI
remains available for ingestion, indexing, and operational checks. The frontend
can deploy to Vercel; the backend image supports Google Cloud Run’s port and
container lifecycle. See [deployment instructions](docs/deployment.md) for the
execution-mode constraints and production configuration.

## Web application

Install Node.js 24, [uv](https://docs.astral.sh/uv/getting-started/installation/),
Python 3.12, and `make`. Configure the services, then either upload your own
financial file or prepare Yahoo Finance data using the CLI setup below:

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
Expand **Reviewer Critique** to inspect the verdict and actionable findings for
each candidate, including rejected versions that never reached the REPL.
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

### Analyze your own financial files

Upload one `.csv`, `.xlsx`, or `.xls` file at a time, up to **4 MiB**. Include at
least one numeric column, such as `Revenue` or `Amount`. Excel imports the first
worksheet; export other sheets separately. Real spreadsheets are messy, so the import
understands:

| In your file | How it is read |
| --- | --- |
| `$1,200.50`, `₹1,20,000`, `1.234,56 €`, `(300)` | Numbers; parentheses mean negative |
| `12%` | A fraction, 0.12 |
| `31/01/2026`, `31 Jan 2026`, `Jan 31, 2026` | Dates |
| `N/A`, `-`, empty cells | Missing in numeric and date columns, never zero |
| Report titles above the column names | Skipped |
| A last row labeled Total | Left out only if it equals the sum of the rows above |
| Excel formulas | The results Excel last saved; nothing is recalculated |

The app shows how it read every column. **It does not guess:** if every date could be
day/month or month/day, currencies are mixed, or one cell is not a number, that column
stays text and the app says why.

The API converts accepted files into typed Parquet, records their schemas and
checksums, and publishes a new FAISS index containing the uploads alongside any
managed Yahoo data. Uploaded sources are labeled as user-provided data. You can
start with uploads alone: importing a file needs neither Yahoo access nor a
Gemini key, although asking a live question still requires `GOOGLE_API_KEY`.
After upload, try a question such as “What is the total Revenue in budget.csv?”

Dates such as `2026-01-31` are always unambiguous. If no date column is recognized, the upload snapshot date is
used for result provenance; it is not presented as a market observation date.

Files belong to one shared trusted workspace. Anyone with its access credentials
can analyze its uploaded data. Set `QUANT_RAG_WORKSPACE_DIR` to private writable
storage; the local default is `.workspace/`, excluded from Git. In production,
use persistent POSIX storage as described in the
[upload deployment instructions](docs/deployment.md#persistent-upload-workspace).

```mermaid
flowchart LR
    Browser[Authenticated browser] --> Web[Next.js frontend / Vercel]
    Web -->|Server-only bearer token| API[FastAPI / Cloud Run or VM]
    API --> Uploads[CSV / Excel to typed Parquet + FAISS]
    Uploads --> Retrieval[Verified Parquet + FAISS schemas]
    API --> Agent[Quant-RAG agent]
    Agent --> Retrieval
    Agent --> Gemini[Gemini code generation]
    Agent --> Review[Independent Reviewer Agent]
    Review -->|Critique: rewrite| Agent
    Review -->|Approved script| Execution[Configured execution backend]
    Execution --> Result[Numeric result + Python + provenance]
    Result --> API
```

### HTTP API

Except for `/healthz`, the routes below require `Authorization: Bearer API_TOKEN`.

| Endpoint | Behavior |
| --- | --- |
| `GET /healthz` | Process liveness; does not call Gemini or download data |
| `GET /readyz` | Checks local configuration, data/index integrity, and the execution backend; returns 503 when not ready |
| `GET /v1/datasets` | Returns verified dataset metadata; returns 503 when data/index is unavailable |
| `POST /v1/queries` | Accepts `{"query":"What is the 30-day moving average of AAPL?"}` and returns the executed result |
| `POST /v1/uploads` | Accepts one multipart `file` field; converts and indexes a CSV/Excel file and returns 201 with `dataset`, `warnings`, and `ready` |
| `GET /openapi.json` | Authenticated OpenAPI schema; interactive `/docs` and `/redoc` are disabled |

Successful analyses return `query`, `answer`, `value`, `unit`, `as_of`, `attempts`,
`code`, `sources`, `reviews`, and `request_id`. `value` can be a finite scalar or a nested
numeric list/object. When the data cannot answer the exact question, the API returns
422 with code `analysis_declined` and a short reason instead of a substitute number.
Other errors use `{ "error": { "code": "...", "message": "...", "request_id": "..." } }`
with an appropriate HTTP status; readiness failures use their status/detail model.
Analysis failures also include a top-level `reviews` array so the audit is
available even when no numerical answer is produced.

### Quantitative review before execution

The writer and reviewer use separate Gemini clients and conversations. Every
generated script is sent to the reviewer together with the question and the same
verified data schemas. Its review covers lookahead bias, rolling-window lengths
and endpoints, chronological alignment, train/test or target leakage, and use of
current fundamentals in historical calculations. It also checks available columns,
units, missing observations, and the requested calculation convention. The
reviewer has no REPL or other tools; its output is a concise verdict and concrete
corrections, rather than another answer to the user's financial question.

A rejected script is never executed. Its critique returns to the writer, with a note
naming any suggested method that the security gate blocks, and the replacement must
pass a fresh review. After approval, the script must also
pass the deterministic AST security gate described below. Static-policy and
runtime-error repairs must both pass fresh review. `QUANT_RAG_MAX_ATTEMPTS` bounds
the total number of generated candidates,
including review rejections; there is no unbounded reviewer retry loop. A reply
in the wrong format is requested once more, and an approval that still lists a
flaw counts as a rejection. An unavailable reviewer or a second malformed verdict
stops the analysis without executing that candidate. There is no option to bypass
review for live CLI or API queries.

Each `reviews` entry contains `attempt`, `code_sha256`, `decision`, `critique`,
and `findings`. Decisions are `approved`, `revision_required`, or `error`;
finding categories are `lookahead_bias`, `rolling_window`, `data_leakage`, and
`other`. The final successful entry must approve the returned code's exact SHA-256
and match its attempt number. Earlier approved candidates may still have failed
at static validation or runtime; approval alone does not mean execution succeeded.
The frontend shows this history under **Reviewer Critique**, and saved result JSON
includes it.

By default the reviewer uses `GEMINI_MODEL` with its own role and context. Set
`GEMINI_REVIEWER_MODEL` to use another available Gemini model with the same private
`GOOGLE_API_KEY`. Each valid candidate adds a review request, increasing latency
and token usage; existing HTTP deadlines and admission limits still apply.
An AI critique can miss errors and is not mathematical proof, a security boundary,
or an independent check of the underlying financial rows.

The asynchronous HTTP handlers run blocking agent work outside the event loop.
The default limit is one upload or analysis per process; excess work receives 429
instead of entering an unbounded queue. Queries contain 1–8000 characters and
query bodies are limited to 32 KiB. Upload files are limited to 4 MiB, with a
separate bounded multipart envelope. The HTTP deadline defaults to 240 seconds. An HTTP
timeout or disconnect does not free a slot while its underlying work is still
running. Logs correlate requests without exposing keys or raw query text. See
[deployment settings](docs/deployment.md#backend-settings) for configuration.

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
git clone https://github.com/akshattikaria/QUANT-RAG-PROGECT-BY-AKSHAT-TIKARIA.git
cd QUANT-RAG-PROGECT-BY-AKSHAT-TIKARIA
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
writer and reviewer responses are scripted. Reviewer approvals are explicitly
labeled as demo protocol fixtures, not live quantitative judgments. `--repair` deliberately generates a nonexistent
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

## Modules and data flow

| Module | Responsibility |
| --- | --- |
| `data_ingestion.py` | Real one-year daily yfinance OHLCV and current basic financials; validation, bounded retries, staged Parquet files, SHA-256 manifest |
| `yfinance_cache.py` | requests-cache SQLite response storage with expiry, using yfinance’s curl transport |
| `retriever.py` | LangChain FAISS schema retrieval, offline embeddings, ticker filtering, persistence and source integrity |
| `agent.py` | Gemini-compatible generation, error feedback, bounded repair, typed numerical JSON validation |
| `reviewer.py` | Separate quantitative review role, strict verdict parsing, exact-code approval, and bounded audit records |
| `code_policy.py` | Shared AST allowlist for imports, operations, and literal Parquet input paths |
| `sandbox.py` | Mandatory static preflight, explicit Docker/subprocess backends, verified Parquet snapshots, deadlines and bounded output |
| `sandbox_worker.py` | Shared LangChain Python REPL worker, policy revalidation, restricted builtins, DATA_DIR input path, and structured exception capture |
| `config.py` | Explicit project `.env` loading, data paths, and validated agent settings |
| `api.py`, `api_config.py` | Authenticated asynchronous endpoints, readiness, request limits, and concurrency control |
| `uploads.py` | Bounded CSV/Excel parsing, typed Parquet, and atomic combined FAISS snapshots |
| `frontend/` | Independent Next.js App Router UI, server-side API proxy, and production access control |
| `Dockerfile` | Non-root FastAPI image with locked runtime dependencies and Cloud Run `PORT` support |
| `main.py` | `ingest`, `index`, `ask`, and deterministic-LLM `demo` commands |

Ingestion defaults to **AAPL, MSFT, TSLA**. `data/` receives six Parquet files and
`manifest.json`. Price columns are `Date, Open, High, Low, Close, Adj Close, Volume`.
Files use `.parquet`, PyArrow, and Zstandard compression with explicit schemas: prices
are float64, volume is int64, and exchange-local trading dates are timezone-naive
`timestamp[ns]`. Fundamentals use nullable int64/float64/string fields and a UTC
`FetchedAt` timestamp. Even entirely missing optional columns retain their declared
types. The version-2 manifest records the exact Arrow types and nullability, checked
against each file’s footer during retrieval.
Fundamentals include market capitalization, revenue, earnings, valuation ratios,
cash, debt, and sector when the provider supplies them. Unavailable optional
fields stay typed nulls; absent or invalid required data fails ingestion. All provider
fetches complete before publication. Individual files are replaced atomically,
with the manifest last; readers reject mismatched hashes during a refresh.
Rerun `index` after every successful refresh. If files have been uploaded, `index`
also republishes the refreshed data to the web app alongside those uploads.

### SQLite HTTP cache

Every yfinance `Ticker` created by ingestion shares one cached session, including
history, financial requests, and retries. The installed yfinance rejects a
`requests_cache.CachedSession` directly, so `yfinance_cache.py` retains its supported
`curl_cffi.Session` transport and uses requests-cache’s SQLite backend and JSON
response serialization. It does not patch yfinance or downgrade the library.

Successful JSON responses from Yahoo’s public financial GET endpoints are reused
across runs for **one hour** by default. Endpoint, ticker, range, interval, and other
query parameters distinguish cache entries; the ephemeral crumb does not. Failed
responses, including 429, malformed/provider-error JSON, consent/cookie/crumb
handshakes, and POST requests are never cached. Expired entries require a fresh
request; errors do not silently serve stale responses. Caching reduces duplicate
requests but cannot guarantee Yahoo will never rate-limit new traffic.

The database defaults to `.cache/yfinance.sqlite`, excluded from Git and the sandbox.
Set `QUANT_RAG_CACHE_PATH` (relative paths resolve from the project root) and
`QUANT_RAG_CACHE_TTL_SECONDS` (1–86400) in `.env` to change it. Only public response
content is stored, without authentication headers or cookies. `FetchedAt` means
this acquisition, which may reuse cached data; it is not the provider’s update time.

### Migrating an existing checkout

Run `make sync` to update an existing `.venv` from `uv.lock`; the four former
requirements files are replaced by `pyproject.toml` and the generated lockfile.
Rebuild with `make sandbox` when using Docker, then rerun
`make run ARGS='ingest'` and `make run ARGS='index'`. Version-1 CSV manifests and
old vector indexes are rejected with migration instructions. Existing CSV files
are not deleted or silently converted; the new manifest references only typed
Parquet files. If Yahoo is unavailable, ingestion still fails rather than inventing
data or treating old CSVs as a successful migration.

The vector store contains schema/metadata documents, not every price row. Its
normalized, deterministic feature-hashing embeddings provide **lexical** retrieval
without another API key or a model download. This is deliberately small and local;
it is not a neural semantic embedding model. Exact ticker filters supplement
FAISS similarity, including coverage for multi-ticker queries. Persistence uses
FAISS plus JSON, never pickle. Keep `vector_store/` application-owned: arbitrary
third-party FAISS binaries are not a supported import format.

## Calculation conventions and limits

- Questions about a price (now, on a date, highest, average, or how much it changed) use
  `Close`. Questions about what an investor earned (returns, what an earlier investment
  is worth now), risk and indicators use `Adj Close`, which counts dividends.
- Prices are daily. A question about the price "right now" gets the latest close, its
  date, and a note that live prices are not available.
- A "30-day moving average" defaults to the latest **30 trading observations**
  of `Adj Close`; request calendar days or `Close` explicitly when needed.
- Yahoo `Close` is split-adjusted even with `auto_adjust=False`. `Adj Close`
  additionally reflects dividends. No missing sessions are filled.
- Volatility, Sharpe ratio, covariance and beta use the sample convention
  (`ddof=1`) unless the question asks for a population statistic.
- A change is the later value minus the earlier one, so a negative number means a fall.
  Answers whose wording contradicts that sign are sent back for repair.
- A value labelled `%` is already multiplied by 100. A fraction labelled `%` is sent back.
- `as_of` identifies the observation/snapshot used, not necessarily today's date.
  Fundamentals are current snapshots, unsuitable for historical point-in-time
  backtests. Financial reporting currency can differ from quote currency.
- Values must be finite numbers or nonempty nested numeric collections. NaN,
  Infinity, malformed JSON, duplicate keys, and out-of-range source dates fail.
- Returned code, reviewer critiques, and hashes make an analysis inspectable.
  Reviewer approval, execution, and output validation do **not** prove that arbitrary model-generated formulas are
  financially correct or used every supplied source. Review generated code for
  consequential analyses. Only the fixed demo calculation has an independent
  numerical reference check.
- Yahoo Finance is an external service with availability/rate limits and data-use
  terms; no exchange data SLA or redistribution license is supplied by this app.

## Execution security

Every generated script passes Python AST validation before either backend can
start an execution process. The worker repeats this validation before compilation
and execution. This gate is independent of the AI review, so a reviewer approval
cannot authorize an operation outside the static policy.

The accepted language is a conservative subset for in-memory quantitative work:

- Imports are limited to `pandas`, `numpy`, `math`, `statistics`, and `datetime`,
  with an allowlist of library operations. Submodule, wildcard, and relative
  imports are rejected. `pd`, `np`, `math`, `json.dumps`, and `DATA_DIR` are already
  available; scripts should not import `json` or `pathlib`.
- Input reads use a literal retrieved filename, for example
  `pd.read_parquet(DATA_DIR / 'AAPL_prices.parquet')`. The filename must be in the
  invocation's allowlist. Arbitrary paths, URLs, other readers, and file writers
  are rejected. Emit results with `print(json.dumps(...))`.
- Dynamic execution and reflection are rejected, including `eval`, `exec`,
  `compile`, `__import__`, all `getattr` calls, and private or dunder attributes.
  Callback dispatch such as `apply`, `agg`, `transform`, and `pipe`, custom
  function/class definitions, and callable aliases are outside the accepted
  subset. Use vectorized expressions, direct reducers, or ordinary loops.

A rejection returns `StaticAnalysisError` with a diagnostic to the writer's
existing bounded repair loop. The replacement must pass a new quantitative
review and static validation. Source size and AST complexity are bounded too.
These checks reduce the available capabilities; they do not prove that Python
or a numerical library cannot be exploited. Subprocess mode remains for trusted
local or single-tenant use.

The REPL is **not** a security boundary. With the default
`USE_DOCKER_SANDBOX=True`, every generated program runs in a fresh Docker container with no network, a non-root user, read-only root and input files,
all capabilities dropped, and `no-new-privileges`. It has a 512 MiB memory limit,
one CPU, 64-process limit, bounded temporary storage and output, and a configurable
wall-clock deadline. Only explicitly retrieved Parquet snapshots are mounted; their
exact bytes must match the retrieved hashes. The host project, Docker socket,
`.env`, and credentials are never mounted or forwarded. Docker proxy variables
are explicitly cleared inside the container. Timeout/error cleanup removes the
invocation's container. If Docker or the image is absent, execution fails closed.

Docker still shares a kernel on Linux (Docker Desktop supplies a Linux VM on
macOS). Keep the runtime patched and use a dedicated worker VM or stronger
isolation for a hostile, multi-tenant deployment. The host Docker daemon and the
locally built image are trusted. The HTTP service requires bearer authentication,
and the frontend has its own production access control. Authentication does not
turn local subprocess execution into an isolation boundary. API subprocess mode
requires both `USE_DOCKER_SANDBOX=False` and `API_ALLOW_SUBPROCESS=true`; there is
no automatic host-REPL fallback. Use a dedicated hardened executor for untrusted
or multi-tenant workloads; an external executor service is not implemented here.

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
two transport retries. The reviewer uses a separate client with the same limits;
`GEMINI_REVIEWER_MODEL` optionally selects its model. A bounded repair loop cannot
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
See `VALIDATION.md` for the actual checks and environmental limitations observed
while building this repository.
