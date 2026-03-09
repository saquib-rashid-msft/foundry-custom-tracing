#!/usr/bin/env python3
"""LLM call wrapper with optional tracing at the call boundary.

Supports two backends:
* **Azure OpenAI** – when ``AZURE_OPENAI_ENDPOINT`` is set, uses the
  ``openai.AzureOpenAI`` client (or async variant).
* **Stub / fallback** – when no endpoint is configured, returns a
  deterministic fake response so the repo is runnable without credentials.

Token-usage metadata from the API response is attached as span attributes
whenever LLM-level tracing is enabled (``TRACE_MODE`` in
``{llm_only, both}``).
"""

from __future__ import annotations

import logging
import os
import time
from dataclasses import dataclass, field
from typing import Any

from opentelemetry import trace
from opentelemetry.trace import StatusCode

from agent_app.tracing import should_trace_llm, start_span

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Response dataclass
# ---------------------------------------------------------------------------

@dataclass
class LLMResponse:
    """Encapsulates the model reply together with usage metadata."""

    text: str
    model: str = "stub"
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    total_tokens: int | None = None
    latency_ms: float = 0.0
    raw: Any = field(default=None, repr=False)


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _build_client() -> Any | None:
    """Build an ``openai.AzureOpenAI`` client if credentials are available."""
    endpoint = os.getenv("AZURE_OPENAI_ENDPOINT")
    api_key = os.getenv("AZURE_OPENAI_API_KEY")
    api_version = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")

    if not endpoint:
        return None

    try:
        import openai  # noqa: WPS433

        if api_key:
            return openai.AzureOpenAI(
                azure_endpoint=endpoint,
                api_key=api_key,
                api_version=api_version,
            )

        # Fall back to DefaultAzureCredential token provider.
        from azure.identity import DefaultAzureCredential, get_bearer_token_provider  # type: ignore[import-untyped]

        credential = DefaultAzureCredential()
        token_provider = get_bearer_token_provider(
            credential, "https://cognitiveservices.azure.com/.default"
        )
        return openai.AzureOpenAI(
            azure_endpoint=endpoint,
            azure_ad_token_provider=token_provider,
            api_version=api_version,
        )
    except Exception:
        logger.exception("Failed to build Azure OpenAI client")
        return None


_CLIENT: Any | None = None
_CLIENT_INIT = False


def _get_client() -> Any | None:
    global _CLIENT, _CLIENT_INIT  # noqa: PLW0603
    if not _CLIENT_INIT:
        _CLIENT = _build_client()
        _CLIENT_INIT = True
    return _CLIENT


def _stub_response(prompt: str) -> LLMResponse:
    """Return a deterministic fake response for local testing."""
    fake_text = f"[stub] Processed prompt of length {len(prompt)}"
    return LLMResponse(
        text=fake_text,
        model="stub-model",
        prompt_tokens=len(prompt.split()),
        completion_tokens=len(fake_text.split()),
        total_tokens=len(prompt.split()) + len(fake_text.split()),
        latency_ms=1.0,
    )


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def call_llm(
    prompt: str,
    *,
    system_message: str = "You are a helpful assistant.",
    run_id: str = "",
    step_name: str = "",
    agent_name: str = "agent",
    model: str | None = None,
) -> LLMResponse:
    """Send *prompt* to the configured LLM and return an ``LLMResponse``.

    When ``should_trace_llm()`` is ``True`` the call is wrapped in an
    OpenTelemetry span named ``llm_call.<step_name>`` with token-usage
    attributes extracted from the SDK response.

    Args:
        prompt: The user/developer prompt text.
        system_message: System-level instruction.
        run_id: Correlation identifier for the current workflow run.
        step_name: Logical step that triggered this call.
        agent_name: Name of the calling agent.
        model: Deployment/model override.

    Returns:
        An ``LLMResponse`` with text and usage metadata.
    """
    deployment = model or os.getenv("AZURE_OPENAI_DEPLOYMENT", "gpt-4o")

    span_attrs: dict[str, Any] = {
        "run_id": run_id,
        "step_name": step_name,
        "agent_name": agent_name,
        # gen_ai.* semantic conventions for Foundry Tracing visibility
        "gen_ai.system": "az.ai.inference",
        "gen_ai.operation.name": "chat",
        "gen_ai.request.model": deployment,
        # Legacy attributes kept for backward compatibility
        "llm.model": deployment,
        "llm.prompt_length": len(prompt),
    }

    def _do_call() -> LLMResponse:
        client = _get_client()
        if client is None:
            logger.info("No Azure OpenAI client; using stub response")
            return _stub_response(prompt)

        t0 = time.perf_counter()
        response = client.chat.completions.create(
            model=deployment,
            messages=[
                {"role": "system", "content": system_message},
                {"role": "user", "content": prompt},
            ],
            temperature=0.2,
        )
        latency = (time.perf_counter() - t0) * 1000

        choice = response.choices[0]
        usage = response.usage

        return LLMResponse(
            text=choice.message.content or "",
            model=response.model or deployment,
            prompt_tokens=usage.prompt_tokens if usage else None,
            completion_tokens=usage.completion_tokens if usage else None,
            total_tokens=usage.total_tokens if usage else None,
            latency_ms=latency,
            raw=response,
        )

    if should_trace_llm():
        with start_span(
            f"chat {deployment}",
            span_attrs,
            kind=trace.SpanKind.CLIENT,
        ) as span:
            result = _do_call()
            # Attach token usage using gen_ai.* semantic conventions
            # so the Foundry Tracing view can parse them.
            span.set_attribute("gen_ai.response.model", result.model)
            span.set_attribute(
                "gen_ai.usage.input_tokens",
                result.prompt_tokens if result.prompt_tokens is not None else -1,
            )
            span.set_attribute(
                "gen_ai.usage.output_tokens",
                result.completion_tokens if result.completion_tokens is not None else -1,
            )
            # Legacy attributes kept for summary output
            span.set_attribute("llm.response_length", len(result.text))
            span.set_attribute(
                "llm.usage.total_tokens",
                result.total_tokens if result.total_tokens is not None else -1,
            )
            span.set_attribute("llm.latency_ms", result.latency_ms)
            if result.prompt_tokens is None:
                span.set_status(
                    StatusCode.OK,
                    "Token usage not returned by SDK",
                )
            return result

    # No LLM-level tracing – just call.
    return _do_call()
