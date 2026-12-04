# Validation record

Validated in the connected Linux cloud workspace with Python 3.12.14 and Docker
29.9.2. This record distinguishes completed checks from blocked external work.

## Completed

- `ruff check .`: passed.
- `ruff format --check .`: passed, 14 Python files.
- `mypy agent.py config.py data_ingestion.py main.py retriever.py sandbox.py sandbox_worker.py`:
  passed, 7 modules.
- `pytest -m 'not docker and not live'`: **109 passed**, 5 deselected.
  Unit-only coverage across the six host application modules: **81%**.
- `QUANT_RAG_RUN_DOCKER_TESTS=1 pytest tests/test_sandbox.py`: **22 passed**,
  including four real Docker integration tests. They cover Pandas calculations,
  SyntaxError/KeyError capture, no network, no secrets/proxy settings, non-root
  execution, read-only inputs, output limits, infinite-loop timeout, and cleanup.
- `python -m pip check`: passed.
- Sandbox image built successfully. The cloud HTTPS proxy required a session-only
  BuildKit CA secret; TLS verification stayed enabled and no CA was committed.
- Confirmed Python 3.12 macOS ARM64 wheels for pinned FAISS, NumPy, and Pandas.
  The pins require macOS **14 or newer**. Actual execution on a Mac was not tested
  in this Linux environment; a macOS CI job is provided but has not run remotely.
- Gemini integration configuration was tested with a dummy key and intercepted
  constructor. The actual `ChatGoogleGenerativeAI` SDK also initialized
  successfully with a placeholder key, without invoking the model. Agent tests
  use deterministic LLM responses. No real key was used
  and no live Gemini call was made, as requested.

## Blocked live-data acceptance check

`python main.py ingest` made real yfinance requests and exhausted its three retry
attempts. The cloud proxy returned `CONNECT tunnel failed, response 403` for
Yahoo Finance. Environment status confirmed restricted networking with no Yahoo
hostname grants. Two narrow environment-change requests returned:

> The confirmation did not complete. No settings changed.

On resuming the goal, access remained blocked. A subsequent narrow grant request
was explicitly rejected by the environment service:

> The published configuration does not allow this network access.

The owner must edit and publish the source environment configuration to permit
the Yahoo hosts before a session-level access request can succeed. This is an
environment policy restriction, not a yfinance parsing error or missing API key.

No authentic CSVs were downloaded, no production FAISS index was built, and the
live end-to-end demo was **not** claimed as passing. Production `data/` contains
only acquisition instructions. Synthetic unit-test fixtures remain exclusively
inside the test suite and are never substituted for real market observations.

The remaining acceptance sequence, after the owner permits Yahoo access, is:

```sh
python main.py ingest
python main.py index
python main.py demo
python main.py demo --repair
QUANT_RAG_RUN_LIVE_TESTS=1 pytest -m live
```

The live acceptance test additionally requires at least 200 observations spanning
at least 330 calendar days for each of the three mature default tickers, and
checks that manifest coverage matches the CSV rows.

Required Yahoo hosts: `query1.finance.yahoo.com`, `query2.finance.yahoo.com`,
`fc.yahoo.com`, `finance.yahoo.com`, `consent.yahoo.com`, `guce.yahoo.com`.
Preserve the existing package-manager network preset. No API key is required for
this acceptance sequence. It uses real financial data, real FAISS retrieval, and
real sandbox execution, with scripted LLM responses only.

The requested `main` push is held until this live pipeline validation succeeds.
The local source commit is prepared for that final step. Remote CI and GitHub
publication therefore remain pending; this repository does not claim a complete
production acceptance or an independent security audit.
