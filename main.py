"""Command-line entry point for real-data ingestion and sandboxed Quant-RAG."""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections.abc import Sequence
from typing import Any

import pandas as pd
from langchain_core.language_models.fake_chat_models import FakeListChatModel

from agent import AnalysisDeclined, QuantAgent
from config import Settings, create_llm, create_reviewer_llm
from data_ingestion import DEFAULT_TICKERS, ingest_data
from retriever import SchemaRetriever
from reviewer import ReviewerAgent
from sandbox import DockerSandbox, ExecutionBackend, SubprocessSandbox
from uploads import UploadStore

LOGGER = logging.getLogger(__name__)
DEMO_QUERY = "What is the 30-day moving average of AAPL?"
DEMO_CODE = """import pandas as pd

frame = pd.read_parquet(DATA_DIR / "AAPL_prices.parquet", engine="pyarrow")
frame = frame.sort_values("Date")
if len(frame) < 30 or frame["Adj Close"].tail(30).isna().any():
    raise ValueError("Need 30 valid trading observations")
value = float(frame["Adj Close"].tail(30).mean())
print(json.dumps({
    "answer": "AAPL mean of the last 30 trading observations of split/dividend-adjusted close",
    "value": value, "unit": "USD",
    "as_of": frame["Date"].iloc[-1].strftime("%Y-%m-%d")
}, allow_nan=False))
"""


def create_sandbox(settings: Settings) -> ExecutionBackend:
    """Select the explicitly configured backend without automatic fallback."""
    if settings.use_docker_sandbox:
        LOGGER.info("Using Docker execution")
        return DockerSandbox(settings.data_dir, settings.sandbox_image, settings.timeout_seconds)
    LOGGER.info(
        "Using local subprocess execution for trusted code; filesystem and network are not isolated"
    )
    return SubprocessSandbox(settings.data_dir, timeout_seconds=settings.timeout_seconds)


def run_demo(settings: Settings, *, repair: bool = False) -> dict[str, Any]:
    """Use scripted LLM responses and real Parquet files with the configured backend."""
    responses = [DEMO_CODE]
    if repair:
        responses.insert(0, DEMO_CODE.replace('frame["Adj Close"]', 'frame["MissingPrice"]'))
    retriever = SchemaRetriever.load(settings.data_dir, settings.index_dir)
    sandbox = create_sandbox(settings)
    result = QuantAgent(
        FakeListChatModel(responses=responses),
        retriever,
        sandbox,
        max_attempts=max(settings.max_attempts, len(responses)),
        reviewer=ReviewerAgent(
            FakeListChatModel(
                responses=[
                    json.dumps(
                        {
                            "approved": True,
                            "critique": "Scripted demo approval; no live quantitative review. "
                            "This demo deliberately exercises execution and repair.",
                            "findings": [],
                        }
                    )
                ]
            )
        ),
    ).answer(DEMO_QUERY)
    # This independent check is fixed trusted code, separate from the REPL worker.
    frame = pd.read_parquet(settings.data_dir / "AAPL_prices.parquet", engine="pyarrow")
    window = frame.sort_values("Date")["Adj Close"].tail(30)
    expected = math.fsum(float(value) for value in window) / 30
    if not math.isclose(result.value, expected, rel_tol=1e-12, abs_tol=1e-10):
        raise RuntimeError("Sandbox result differs from the independent numerical check")
    if result.attempts != len(responses):
        raise RuntimeError("Demo did not exercise the expected number of attempts")
    payload = result.to_dict()
    payload["validation"] = {
        "llm": "scripted writer and reviewer responses; no Gemini API call",
        "data": "local Yahoo Finance Parquet files checked against ingestion manifest",
        "independent_value": expected,
        "matched": True,
    }
    return payload


def parser() -> argparse.ArgumentParser:
    """Define ingestion, indexing, live query, and no-key validation commands."""
    result = argparse.ArgumentParser(description=__doc__)
    commands = result.add_subparsers(dest="command", required=True)
    ingest = commands.add_parser("ingest", help="Download real one-year Yahoo Finance data")
    ingest.add_argument("--tickers", nargs="+", default=list(DEFAULT_TICKERS))
    commands.add_parser("index", help="Build the local FAISS schema index")
    ask = commands.add_parser("ask", help="Generate and execute analysis with Gemini")
    ask.add_argument("query")
    demo = commands.add_parser("demo", help="Validate scripted LLM responses on real Parquet files")
    demo.add_argument("--repair", action="store_true", help="Inject KeyError and verify recovery")
    return result


def main(argv: Sequence[str] | None = None) -> int:
    """Write JSON to stdout and operational logs to stderr; fail with nonzero status."""
    arguments = parser().parse_args(argv)
    try:
        settings = Settings.load()
        if arguments.command == "ingest":
            payload = ingest_data(
                settings.data_dir,
                tickers=arguments.tickers,
                cache_path=settings.cache_path,
                cache_ttl_seconds=settings.cache_ttl_seconds,
            )
        elif arguments.command == "index":
            SchemaRetriever.build(settings.data_dir, settings.index_dir)
            # The API serves a pinned copy of this data once a file is uploaded.
            refreshed = (
                settings.workspace_dir is not None
                and UploadStore(settings, settings.workspace_dir).refresh_managed_data()
            )
            payload = {
                "status": "indexed",
                "index_dir": str(settings.index_dir),
                "upload_workspace_refreshed": refreshed,
            }
        elif arguments.command == "demo":
            payload = run_demo(settings, repair=arguments.repair)
        else:
            model = create_llm(settings)
            retriever = SchemaRetriever.load(settings.data_dir, settings.index_dir)
            sandbox = create_sandbox(settings)
            payload = (
                QuantAgent(
                    model,
                    retriever,
                    sandbox,
                    settings.max_attempts,
                    reviewer=ReviewerAgent(create_reviewer_llm(settings)),
                )
                .answer(arguments.query)
                .to_dict()
            )
        print(json.dumps(payload, indent=2, allow_nan=False))
        return 0
    except (KeyboardInterrupt, BrokenPipeError):
        return 130
    except AnalysisDeclined as exc:
        print(f"Cannot answer from the available data: {exc.reason}", file=sys.stderr)
        return 1
    except Exception as exc:
        # SDK exception strings may contain request details: keep this diagnostic typed.
        LOGGER.error("Command %s failed (%s)", arguments.command, type(exc).__name__)
        print(
            "Command failed. Check logs, data/index freshness, "
            "execution backend, network, and .env.",
            file=sys.stderr,
        )
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
