# Quant-RAG

Quant-RAG retrieves financial dataset **schemas**, asks Gemini to write a Pandas/NumPy
calculation, executes it through LangChain's `PythonREPLTool` inside a disposable
Docker container, and returns the calculated JSON value with its code and data
provenance. Python errors and invalid output trigger a bounded code-repair loop.

## Quick start: Apple Silicon macOS or Linux

Use Python **3.12** and a running Docker Engine or Docker Desktop. The pinned
native wheels require macOS **14 or newer**. On Apple Silicon,
use native ARM64 Python and Docker Desktop; no Rosetta or Intel-only FAISS build is
required. The Dockerfile uses a multi-architecture Python base image. All host
paths use `pathlib`; `/data` is the isolated Linux container's input mount.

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

`demo` requires authentic downloaded CSVs and the real Docker sandbox. Only the
LLM responses are scripted. `--repair` deliberately generates a nonexistent
column, receives `KeyError`, then runs the corrected program. It independently
checks the resulting 30-observation mean using `math.fsum`. Neither command
needs an API key, contacts Gemini, or substitutes mock market data.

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
| `data_ingestion.py` | Real one-year daily yfinance OHLCV and current basic financials; validation, bounded retries, staged CSVs, SHA-256 manifest |
| `retriever.py` | LangChain FAISS schema retrieval, offline embeddings, ticker filtering, persistence and source integrity |
| `agent.py` | Gemini-compatible generation, error feedback, bounded repair, typed numerical JSON validation |
| `sandbox.py` | Restricted container lifecycle, allowlisted CSV snapshots, source-hash verification, resource/output limits |
| `sandbox_worker.py` | Container-only LangChain Python REPL and structured exception capture |
| `config.py` | Explicit project `.env` loading and validated settings |
| `main.py` | `ingest`, `index`, `ask`, and deterministic-LLM `demo` commands |

Ingestion defaults to **AAPL, MSFT, TSLA**. `data/` receives six CSVs and
`manifest.json`. Price columns are `Date, Open, High, Low, Close, Adj Close, Volume`.
Fundamentals include market capitalization, revenue, earnings, valuation ratios,
cash, debt, and sector when the provider supplies them. Unavailable optional
fields stay empty; absent or invalid required data fails ingestion. All provider
fetches complete before publication. Individual files are replaced atomically,
with the manifest last; readers reject mismatched hashes during a refresh.
Rerun `index` after every successful refresh.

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

The REPL is **not** a security boundary. Every generated program runs in a fresh
Docker container with no network, a non-root user, read-only root and input files,
all capabilities dropped, and `no-new-privileges`. It has a 512 MiB memory limit,
one CPU, 64-process limit, bounded temporary storage and output, and a configurable
wall-clock deadline. Only explicitly retrieved CSV snapshots are mounted; their
exact bytes must match the retrieved hashes. The host project, Docker socket,
`.env`, and credentials are never mounted or forwarded. Docker proxy variables
are explicitly cleared inside the container. Timeout/error cleanup removes the
invocation's container. If Docker or the image is absent, execution fails closed.

Docker still shares a kernel on Linux (Docker Desktop supplies a Linux VM on
macOS). Keep the runtime patched and use a dedicated worker VM or stronger
isolation for a hostile, multi-tenant deployment. The host Docker daemon and the
locally built image are trusted. Do not expose this CLI as an unauthenticated
public code-execution API. There is no unsafe host-REPL fallback.

## Tests and checks

```sh
python -m pip install -r requirements-dev.txt
ruff check .
ruff format --check .
mypy agent.py config.py data_ingestion.py main.py retriever.py sandbox.py sandbox_worker.py
pytest -m 'not docker and not live'
QUANT_RAG_RUN_DOCKER_TESTS=1 pytest -m docker
QUANT_RAG_RUN_LIVE_TESTS=1 pytest -m live
```

Unit tests use small explicitly synthetic fixtures to exercise validation and
failure boundaries. They do not populate production `data/`. Docker tests run
real REPL processes and check timeouts, output exhaustion, permissions, isolation,
and error capture. The opt-in live pipeline test downloads actual Yahoo Finance
data and uses only scripted LLM responses. Live external-service tests are kept
out of default CI. CI includes Python 3.12 Linux/macOS checks and Linux Docker tests.
`requirements-lock.txt` records the tested Python environment's transitive versions;
`requirements.txt` is the supported direct-dependency install surface.

## Operations and troubleshooting

Set `QUANT_RAG_MAX_ATTEMPTS` (1–10, default 3),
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
