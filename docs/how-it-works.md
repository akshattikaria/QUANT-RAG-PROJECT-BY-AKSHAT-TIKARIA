# How it works

The steps behind an answer, the data rules, and the HTTP API. See also
[setup](setup.md), [security](security.md), and [deployment](deployment.md).

Quant-RAG retrieves financial dataset **schemas**, asks Gemini to write a Pandas/NumPy
calculation, executes it through LangChain's `PythonREPLTool` inside a disposable
Docker container by default, and returns the calculated JSON value with its code and data
provenance. Python errors and output that fails the [built-in checks](#built-in-checks)
feed a bounded rewrite loop. An optional **Reviewer Agent**, off by default, can also check
each candidate for quantitative logic flaws before execution.

The application has two independently deployable services: a **FastAPI backend**
in `api.py` and a **Next.js / React / Tailwind frontend** in `frontend/`. The CLI
remains available for ingestion, indexing, and operational checks. The frontend
can deploy to Vercel; the backend image supports Google Cloud Run’s port and
container lifecycle. See [deployment instructions](deployment.md) for the
execution-mode constraints and production configuration.

```mermaid
flowchart LR
    Browser[Authenticated browser] --> Web[Next.js frontend / Vercel]
    Web -->|Server-only bearer token| API[FastAPI / Cloud Run or VM]
    API --> Uploads[CSV / Excel to typed Parquet + FAISS]
    Uploads --> Retrieval[Verified Parquet + FAISS schemas]
    API --> Agent[Quant-RAG agent]
    Agent --> Retrieval
    Agent --> Gemini[Gemini code generation]
    Agent --> Execution[Configured execution backend]
    Agent -.->|Only if turned on| Review[Reviewer Agent]
    Review -.->|Critique or approval| Agent
    Execution --> Checks[Built-in checks]
    Checks -->|Error: rewrite| Agent
    Checks --> Result[Numeric result + Python + provenance]
    Result --> API
```

## Your own files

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
[upload deployment instructions](deployment.md#persistent-upload-workspace).

## HTTP API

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

## Built-in checks

These run on every result, need no AI call, and send a failing program back to be fixed:

- The result has finite numbers, a unit, and a date the data covers.
- Words such as "rose" and "fell" agree with the sign of the number.
- A value labelled `%` is already multiplied by 100.
- A question about the start of a year, such as "the first trading day of 2026", uses a
  row from that year and says which date it used. The check reads the date the answer
  gives, so it cannot catch a program that states a date it did not use.
- "If I had put $1,000 into Microsoft" counts dividends, unless the question says otherwise.

When a question asks about "now" and the answer comes from the latest daily prices, a note
that live prices are not available is added. When the data cannot answer the question, the
program gives a reason instead of a number, and that reason is what you see.

## Optional review before execution

Set `USE_AI_REVIEWER=True` to have a second AI check each program before it runs. It is off
by default because it did not improve accuracy overall in [testing](../README.md#how-accurate-is-it)
and nearly doubled the time and cost. The rest of this section applies when it is on; when
it is off, `reviews` is an empty list.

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
pass the deterministic AST [security gate](security.md). Static-policy and
runtime-error repairs must both pass fresh review. `QUANT_RAG_MAX_ATTEMPTS` bounds
the total number of generated candidates,
including review rejections; there is no unbounded reviewer retry loop. A reply
in the wrong format is requested once more, and an approval that still lists a
flaw counts as a rejection. An unavailable reviewer or a second malformed verdict
stops the analysis without executing that candidate.

Each `reviews` entry contains `attempt`, `code_sha256`, `decision`, `critique`,
and `findings`. Decisions are `approved`, `revision_required`, or `error`;
finding categories are `lookahead_bias`, `rolling_window`, `data_leakage`, and
`other`. The final successful entry must approve the returned code's exact SHA-256
and match its attempt number. Earlier approved candidates may still have failed
at static validation or runtime; approval alone does not mean execution succeeded.
The frontend shows this history under **Reviewer Critique**, and saved result JSON
includes it.

The reviewer uses `GEMINI_MODEL` with its own role and context. Set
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
[deployment settings](deployment.md#backend-settings) for configuration.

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

The vector store contains schema/metadata documents, not every price row. Its
normalized, deterministic feature-hashing embeddings provide **lexical** retrieval
without another API key or a model download. This is deliberately small and local;
it is not a neural semantic embedding model. Exact ticker filters supplement
FAISS similarity, including coverage for multi-ticker queries. Persistence uses
FAISS plus JSON, never pickle. Keep `vector_store/` application-owned: arbitrary
third-party FAISS binaries are not a supported import format.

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
