FROM python:3.12-slim-bookworm AS dependencies
COPY --from=ghcr.io/astral-sh/uv:0.13.9 /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_PYTHON_DOWNLOADS=never UV_NO_CACHE=1
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --python /usr/local/bin/python

FROM python:3.12-slim-bookworm AS runtime
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    ARROW_IO_THREADS=1 \
    PORT=8080
WORKDIR /app
COPY --chmod=0444 api.py api_config.py agent.py config.py data_ingestion.py main.py \
    retriever.py reviewer.py sandbox.py sandbox_worker.py code_policy.py yfinance_cache.py uploads.py \
    column_types.py ./
RUN mkdir -p /app/data /app/vector_store /app/.cache /app/.workspace \
    && chown 10001:10001 /app/data /app/vector_store /app/.cache /app/.workspace
COPY --from=dependencies /app/.venv /app/.venv
USER 10001:10001
EXPOSE 8080
# One worker preserves the API's per-instance admission limit. Cloud Run supplies
# PORT and terminates TLS. No daemon, credentials, or market data are baked in.
CMD ["sh", "-c", "exec /app/.venv/bin/uvicorn api:app --host 0.0.0.0 --port \"${PORT:-8080}\" --workers 1 --limit-concurrency 16 --timeout-keep-alive 5 --timeout-graceful-shutdown 10 --no-access-log --no-proxy-headers"]
