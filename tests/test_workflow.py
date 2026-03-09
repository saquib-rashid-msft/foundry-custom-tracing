#!/usr/bin/env python3
"""Tests for the custom tracing repro."""

from __future__ import annotations

import asyncio
import os
import uuid

import pytest

from agent_app.tracing import init_tracing, shutdown_tracing
from agent_app.workflow import WorkflowResult, run_workflow


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------

@pytest.fixture(autouse=True)
def _setup_trace_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Ensure stub mode (no real Azure calls) and initialise tracing."""
    monkeypatch.delenv("AZURE_OPENAI_ENDPOINT", raising=False)
    monkeypatch.delenv("AZURE_OPENAI_API_KEY", raising=False)
    monkeypatch.delenv("APPLICATIONINSIGHTS_CONNECTION_STRING", raising=False)


@pytest.fixture()
def _init_tracing() -> None:
    """Initialise and tear down tracing for tests that need it."""
    init_tracing()
    yield  # type: ignore[misc]
    shutdown_tracing()


# ---------------------------------------------------------------------------
# Unit: workflow returns expected structure
# ---------------------------------------------------------------------------

class TestWorkflowBasic:
    """Verify the workflow produces correct output in stub mode."""

    def test_single_run_returns_result(self, monkeypatch: pytest.MonkeyPatch, _init_tracing: None) -> None:
        monkeypatch.setenv("TRACE_MODE", "both")
        result = run_workflow("Tell me about Contoso", run_id="test01")

        assert isinstance(result, WorkflowResult)
        assert result.run_id == "test01"
        assert result.response  # non-empty
        assert result.token_usage_captured is True  # stub always returns counts

    def test_custom_only_creates_spans(self, monkeypatch: pytest.MonkeyPatch, _init_tracing: None) -> None:
        monkeypatch.setenv("TRACE_MODE", "custom_only")
        result = run_workflow("Calculate 1+1", run_id="test02")

        assert "orchestrator" in result.spans_created
        assert "intent_classification" in result.spans_created
        assert "entity_refinement" in result.spans_created
        assert "planner" in result.spans_created
        assert "tool_exec" in result.spans_created
        assert "response_generation" in result.spans_created

    def test_llm_only_no_custom_spans(self, monkeypatch: pytest.MonkeyPatch, _init_tracing: None) -> None:
        monkeypatch.setenv("TRACE_MODE", "llm_only")
        result = run_workflow("Lookup Northwind", run_id="test03")

        assert result.spans_created == []  # no custom spans

    def test_both_mode_has_custom_and_token_usage(self, monkeypatch: pytest.MonkeyPatch, _init_tracing: None) -> None:
        monkeypatch.setenv("TRACE_MODE", "both")
        result = run_workflow("Summarise something", run_id="test04")

        assert len(result.spans_created) >= 6  # orchestrator + 5 steps
        assert result.token_usage_captured is True


# ---------------------------------------------------------------------------
# Concurrency: 10 parallel runs with unique run_ids
# ---------------------------------------------------------------------------

class TestConcurrency:
    """Validate that concurrent runs produce isolated traces."""

    def test_parallel_runs_have_unique_ids(self, monkeypatch: pytest.MonkeyPatch, _init_tracing: None) -> None:
        monkeypatch.setenv("TRACE_MODE", "both")

        queries = [
            f"Query number {i}" for i in range(10)
        ]

        async def _run_all() -> list[WorkflowResult]:
            loop = asyncio.get_running_loop()
            tasks = []
            for i, q in enumerate(queries):
                rid = uuid.uuid4().hex[:8]
                tasks.append(loop.run_in_executor(None, lambda q=q, r=rid: run_workflow(q, run_id=r)))
            return list(await asyncio.gather(*tasks))

        results = asyncio.run(_run_all())

        assert len(results) == 10
        run_ids = [r.run_id for r in results]
        assert len(set(run_ids)) == 10, "All run_ids must be unique"

    def test_parallel_runs_each_have_spans(self, monkeypatch: pytest.MonkeyPatch, _init_tracing: None) -> None:
        monkeypatch.setenv("TRACE_MODE", "both")

        async def _run_all() -> list[WorkflowResult]:
            loop = asyncio.get_running_loop()
            tasks = []
            for i in range(10):
                rid = uuid.uuid4().hex[:8]
                q = f"Concurrent query {i}"
                tasks.append(loop.run_in_executor(None, lambda q=q, r=rid: run_workflow(q, run_id=r)))
            return list(await asyncio.gather(*tasks))

        results = asyncio.run(_run_all())

        for r in results:
            assert "orchestrator" in r.spans_created
            assert len(r.spans_created) >= 6
            assert r.token_usage_captured is True

    def test_trace_ids_are_distinct(self, monkeypatch: pytest.MonkeyPatch, _init_tracing: None) -> None:
        monkeypatch.setenv("TRACE_MODE", "both")

        async def _run_all() -> list[WorkflowResult]:
            loop = asyncio.get_running_loop()
            tasks = []
            for i in range(5):
                rid = uuid.uuid4().hex[:8]
                q = f"Trace isolation query {i}"
                tasks.append(loop.run_in_executor(None, lambda q=q, r=rid: run_workflow(q, run_id=r)))
            return list(await asyncio.gather(*tasks))

        results = asyncio.run(_run_all())
        trace_ids = [r.trace_id for r in results if r.trace_id]
        # In threaded execution with OTel, each orchestrator span starts a new
        # trace unless context is explicitly propagated, so ids should differ.
        assert len(set(trace_ids)) == len(trace_ids), "Trace IDs should be unique per run"


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

class TestTools:
    """Verify stubbed tool functions."""

    def test_lookup_entity_found(self) -> None:
        from agent_app.tools import lookup_entity
        import json

        result = json.loads(lookup_entity("Contoso"))
        assert result["full_name"] == "Contoso Ltd."

    def test_lookup_entity_not_found(self) -> None:
        from agent_app.tools import lookup_entity
        import json

        result = json.loads(lookup_entity("Fabrikam"))
        assert "error" in result

    def test_calculate(self) -> None:
        from agent_app.tools import calculate
        import json

        result = json.loads(calculate("2 + 3 * 4"))
        assert result["result"] == 14

    def test_fingerprint(self) -> None:
        from agent_app.tools import fingerprint
        import json

        result = json.loads(fingerprint("hello"))
        assert "hash" in result
        assert result["length"] == 5
