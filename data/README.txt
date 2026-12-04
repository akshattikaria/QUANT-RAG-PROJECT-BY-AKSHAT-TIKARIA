Run `make run ARGS='ingest'` to fetch authentic one-year Yahoo Finance prices and
current basic financial snapshots for AAPL, MSFT, and TSLA. Ingestion writes six
typed .parquet files plus a version-2 manifest.json containing Arrow schemas,
nullability, acquisition timestamps, and SHA-256 provenance. HTTP responses are
cached in ../.cache/yfinance.sqlite (one-hour TTL by default). No sample or
fabricated market data is supplied. Rebuild the index after ingestion.
