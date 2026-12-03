Run `python main.py ingest` to fetch authentic one-year Yahoo Finance prices and
current basic financial snapshots for AAPL, MSFT, and TSLA. Ingestion writes six
CSVs plus manifest.json with schemas, timestamps, and SHA-256 provenance.
No sample or fabricated market prices are provided. The CLI stops on provider errors.
