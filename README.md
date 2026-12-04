# Quant-RAG

Quant-RAG retrieves financial dataset **schemas**, asks Gemini to write a Pandas/NumPy
calculation, executes it through LangChain's `PythonREPLTool` inside a disposable
Docker container by default, and returns the calculated JSON value with its code and data
provenance. Python errors and invalid output trigger a bounded code-repair loop.

## Quick start: Apple Silicon macOS or Linux

Use Python **3.12** and a running Docker Engine or Docker Desktop. The pinned
native wheels require macOS **14 or newer**. On Apple Silicon,
use native ARM64 Python and Docker Desktop; no Rosetta or Intel-only FAISS build is
required. The Dockerfile uses a multi-architecture Python base image. All host
paths use `pathlib`. Generated scripts use the worker-provided `DATA_DIR` Path,
which points to `/data` in Docker or a temporary snapshot directory in local mode.

```sh
git clone https://github.com/akshattikaria/QUANT-RAG-PROGECT-BY-AKSHAT-TIKARIA.git
cd QUANT-RAG-PROGECT-BY-AKSHAT-TIKARIA
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
docker build -f Dockerfile.sandbox -t quant-rag-sandbox:local .
cp .env.example .env
python main.py ingest
python main.py index
python main.py demo
python main.py demo --repair
```

`demo` requires authentic downloaded Parquet files and the configured execution backend. Only the
LLM responses are scripted. `--repair` deliberately generates a nonexistent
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
for cleanup in this mode. Install the normal requirements; you can skip the
Docker image build. The agent's result validation and self-repair loop are the
same for both backends.

Subprocess mode is for **trusted local testing**. It runs with your user account's
filesystem and network access, without Docker's CPU/memory quotas or isolation.
The child gets a minimal environment without forwarded API keys, a private working
directory, hash-checked input snapshots, one numerical-library thread, bounded
output, and a wall-clock timeout. These controls are not an operating-system
security boundary; code can still access host files. `USE_DOCKER_SANDBOX=True`
remains the default for generated code you do not trust. A Docker failure never
automatically switches to local execution.

For arbitrary questions, put your own `GOOGLE_API_KEY` in your local `.env`, then:

```sh
python main.py ask "What is the 30-day moving average of AAPL?"
python main.py ask "Compare the annualized daily return volatility of AAPL and MSFT."
```

Do not paste keys into code or commit `.env`. Exported environment variables take
precedence over `.env`. `GEMINI_MODEL` defaults to `gemini-2.5-flash` and can be
changed to a model available to your account. No real Gemini credentials or API
calls are used by the automated tests. Output JSON goes to stdout; logs go to stderr.

## Modules and data flow

| Module | Responsibility |
| --- | --- |
| `data_ingestion.py` | Real one-year daily yfinance OHLCV and current basic financials; validation, bounded retries, staged Parquet files, SHA-256 manifest |
| `yfinance_cache.py` | requests-cache SQLite response storage with expiry, using yfinance’s curl transport |
| `retriever.py` | LangChain FAISS schema retrieval, offline embeddings, ticker filtering, persistence and source integrity |
| `agent.py` | Gemini-compatible generation, error feedback, bounded repair, typed numerical JSON validation |
| `sandbox.py` | Explicit Docker/subprocess backends, verified Parquet snapshots, deadlines and bounded output |
| `sandbox_worker.py` | Shared LangChain Python REPL worker, DATA_DIR input path, and structured exception capture |
| `config.py` | Explicit project `.env` loading and validated settings |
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
Rerun `index` after every successful refresh.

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

Install the updated requirements, rebuild `quant-rag-sandbox:local` when using Docker, then rerun
`python main.py ingest` and `python main.py index`. Version-1 CSV manifests and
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

- A "30-day moving average" defaults to the latest **30 trading observations**
  of `Adj Close`; request calendar days or `Close` explicitly when needed.
- Yahoo `Close` is split-adjusted even with `auto_adjust=False`. `Adj Close`
  additionally reflects dividends. No missing sessions are filled.
- `as_of` identifies the observation/snapshot used, not necessarily today's date.
  Fundamentals are current snapshots, unsuitable for historical point-in-time
  backtests. Financial reporting currency can differ from quote currency.
- Values must be finite numbers or nonempty nested numeric collections. NaN,
  Infinity, malformed JSON, duplicate keys, and out-of-range source dates fail.
- Returned code and source hashes make an analysis inspectable. Execution and
  output validation do **not** prove that arbitrary model-generated formulas are
  financially correct or used every supplied source. Review generated code for
  consequential analyses. Only the fixed demo calculation has an independent
  numerical reference check.
- Yahoo Finance is an external service with availability/rate limits and data-use
  terms; no exchange data SLA or redistribution license is supplied by this app.

## Execution security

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
locally built image are trusted. Do not expose this CLI as an unauthenticated
public code-execution API. Local subprocess execution is available only through the explicit configuration
flag described above; there is no automatic host-REPL fallback.

## Tests and checks

```sh
python -m pip install -r requirements-dev.txt
ruff check .
ruff format --check .
mypy agent.py config.py data_ingestion.py main.py retriever.py sandbox.py sandbox_worker.py yfinance_cache.py
pytest -m 'not docker and not live'
QUANT_RAG_RUN_DOCKER_TESTS=1 pytest -m docker
QUANT_RAG_RUN_LIVE_TESTS=1 pytest -m live
```

Cache tests use a local HTTP server and real SQLite/curl requests to check cache
persistence, expiry, query separation, and bypass behavior without accessing Yahoo.
Subprocess tests exercise actual child processes, including error recovery and
timeouts, without Docker. Unit tests use small explicitly synthetic fixtures to exercise validation and
failure boundaries. They do not populate production `data/`. Docker tests run
real REPL processes and check timeouts, output exhaustion, permissions, isolation,
and error capture. The opt-in live pipeline test downloads actual Yahoo Finance
data and uses only scripted LLM responses. Live external-service tests are kept
out of default CI. CI includes Python 3.12 Linux/macOS checks and Linux Docker tests.
`requirements-lock.txt` records the tested Python environment's transitive versions;
`requirements.txt` is the supported direct-dependency install surface.

## Operations and troubleshooting

Set `USE_DOCKER_SANDBOX` (`True` by default), `QUANT_RAG_MAX_ATTEMPTS` (1–10, default 3),
`QUANT_RAG_TIMEOUT_SECONDS` (1–300, default 30), and
`QUANT_RAG_SANDBOX_IMAGE` in `.env`. The model has a 60-second request timeout and
two transport retries. A bounded repair loop cannot fix unavailable infrastructure.

If ingestion fails, check Yahoo access and rate limits; no stale or fabricated
fallback data is substituted. Restricted networks must permit yfinance's Yahoo
Finance query and consent endpoints. Gemini requests additionally require Google
API access, only for `ask`. Never disable TLS certificate verification. Corporate
or cloud build proxies may require their CA bundle mounted as a BuildKit secret;
keep that session certificate out of repository files and image layers.

If ingestion is interrupted during publication, rerun ingestion before indexing.
After a crash, remove `data/.ingestion.lock` only after confirming no ingestion is
running. A stale index or a data change during generation fails safely: refresh
and rebuild before retrying. Logs intentionally avoid printing API credentials.
See `VALIDATION.md` for the actual checks and environmental limitations observed
while building this repository.
