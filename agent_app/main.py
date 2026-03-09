#!/usr/bin/env python3
"""Entrypoint for the Foundry observability repro.

Usage::

    # Run with default settings (TRACE_MODE=both, 10 concurrent runs)
    python -m agent_app.main

    # Override trace mode and concurrency via env vars
    TRACE_MODE=custom_only python -m agent_app.main --concurrency 5

    # Or via CLI flags
    python -m agent_app.main --trace-mode llm_only --concurrency 3
"""

from __future__ import annotations

import argparse
import asyncio
import logging
import os
import sys
import uuid
from pathlib import Path

from dotenv import load_dotenv

from agent_app.tracing import get_trace_mode, init_tracing, shutdown_tracing
from agent_app.workflow import WorkflowResult, run_workflow

EXIT_SUCCESS = 0
EXIT_FAILURE = 1
EXIT_ERROR = 2

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Sample queries for concurrent runs
# ---------------------------------------------------------------------------

SAMPLE_QUERIES: list[str] = [
    "Tell me about Contoso's enterprise offerings.",
    "What is 42 * 17 + 3?",
    "Summarise the history of Northwind Traders.",
    "Look up Adventure Works and describe their region.",
    "Calculate (100 + 250) / 7.",
    "Who is Contoso and what domain are they in?",
    "Fingerprint this text: hello world",
    "What entities are in 'Contoso and Northwind partnership'?",
    "Summarise: The quick brown fox jumps over the lazy dog repeatedly.",
    "Look up an unknown company called Fabrikam.",
]


# ---------------------------------------------------------------------------
# Async runner
# ---------------------------------------------------------------------------

async def _run_single(query: str, run_id: str) -> WorkflowResult:
    """Execute one workflow run in the default executor (thread pool)."""
    loop = asyncio.get_running_loop()
    return await loop.run_in_executor(None, lambda: run_workflow(query, run_id=run_id))


async def run_concurrent(queries: list[str], concurrency: int) -> list[WorkflowResult]:
    """Run *concurrency* workflow executions in parallel.

    Args:
        queries: List of user queries; cycled if fewer than *concurrency*.
        concurrency: Number of parallel runs.

    Returns:
        List of ``WorkflowResult`` objects.
    """
    tasks: list[asyncio.Task[WorkflowResult]] = []
    for i in range(concurrency):
        query = queries[i % len(queries)]
        run_id = uuid.uuid4().hex[:8]
        tasks.append(asyncio.create_task(_run_single(query, run_id)))
    return list(await asyncio.gather(*tasks))


# ---------------------------------------------------------------------------
# Pretty printing
# ---------------------------------------------------------------------------

def print_summary(results: list[WorkflowResult], trace_mode: str) -> None:
    """Print a compact per-run summary to stdout."""
    divider = "-" * 72
    print(f"\n{'=' * 72}")
    print(f"  TRACE MODE : {trace_mode}")
    print(f"  TOTAL RUNS : {len(results)}")
    print(f"{'=' * 72}\n")

    for r in results:
        print(divider)
        print(f"  run_id          : {r.run_id}")
        print(f"  trace_id        : {r.trace_id or 'n/a'}")
        print(f"  query           : {r.query[:60]}")
        print(f"  intent          : {r.intent}")
        print(f"  entities        : {r.entities}")
        print(f"  plan steps      : {len(r.plan)}")
        print(f"  tool outputs    : {len(r.tool_outputs)}")
        print(f"  response        : {r.response[:80]}...")
        print(f"  spans created   : {r.spans_created}")
        print(f"  token usage     : {'YES' if r.token_usage_captured else 'NO'}")

        # Per-LLM-call breakdown
        for idx, llm in enumerate(r.llm_calls):
            tok = (
                f"prompt={llm.prompt_tokens} compl={llm.completion_tokens} total={llm.total_tokens}"
                if llm.total_tokens is not None
                else "None"
            )
            print(f"    llm_call[{idx}] model={llm.model} tokens=({tok}) latency={llm.latency_ms:.0f}ms")

    print(divider)
    captured_count = sum(1 for r in results if r.token_usage_captured)
    print(f"\n  Runs with token usage captured: {captured_count}/{len(results)}")
    print()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def create_parser() -> argparse.ArgumentParser:
    """Create and configure argument parser."""
    parser = argparse.ArgumentParser(
        description="Run the Foundry observability repro workflow",
    )
    parser.add_argument(
        "--trace-mode",
        choices=["custom_only", "llm_only", "both"],
        default=None,
        help="Override TRACE_MODE env var",
    )
    parser.add_argument(
        "--concurrency",
        type=int,
        default=10,
        help="Number of parallel workflow runs (default: 10)",
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Enable DEBUG logging",
    )
    return parser


def configure_logging(verbose: bool = False) -> None:
    """Configure logging based on verbosity level."""
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(
        level=level,
        format="%(asctime)s %(levelname)-8s %(name)s: %(message)s",
    )


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> int:
    """Main entry point for the script."""
    # Load .env if present
    env_path = Path(__file__).resolve().parent.parent / ".env"
    if env_path.exists():
        load_dotenv(env_path)

    parser = create_parser()
    args = parser.parse_args()
    configure_logging(args.verbose)

    # Allow CLI to override env var
    if args.trace_mode:
        os.environ["TRACE_MODE"] = args.trace_mode

    trace_mode = get_trace_mode()
    logger.info("Starting repro with TRACE_MODE=%s, concurrency=%d", trace_mode, args.concurrency)

    init_tracing()

    try:
        results = asyncio.run(run_concurrent(SAMPLE_QUERIES, args.concurrency))
        print_summary(results, trace_mode)
    except KeyboardInterrupt:
        print("\nInterrupted by user", file=sys.stderr)
        return 130
    except Exception as exc:
        logger.exception("Workflow failed")
        print(f"Error: {exc}", file=sys.stderr)
        return EXIT_FAILURE
    finally:
        shutdown_tracing()

    return EXIT_SUCCESS


if __name__ == "__main__":
    sys.exit(main())
