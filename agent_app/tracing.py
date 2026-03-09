#!/usr/bin/env python3
"""OpenTelemetry tracing setup and helpers for the Foundry observability repro.

Provides two layers of instrumentation:
1. **Custom spans** – wrap each workflow step with a named span.
2. **LLM-call spans** – wrap each model invocation at the call boundary.

A ``TRACE_MODE`` environment variable (``custom_only``, ``llm_only``, ``both``)
controls which layer is active so the same workflow can be exercised under
different observability configurations.
"""

from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import Any, Generator, Literal

from opentelemetry import trace
from opentelemetry.sdk.resources import Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import (
    BatchSpanProcessor,
    ConsoleSpanExporter,
    SimpleSpanProcessor,
)
from opentelemetry.trace import StatusCode

logger = logging.getLogger(__name__)

TraceMode = Literal["custom_only", "llm_only", "both"]

_TRACER_NAME = "custom_tracing"
_provider: TracerProvider | None = None


# ---------------------------------------------------------------------------
# Initialisation
# ---------------------------------------------------------------------------

def get_trace_mode() -> TraceMode:
    """Return the active trace mode from the environment."""
    raw = os.getenv("TRACE_MODE", "both").strip().lower()
    if raw not in ("custom_only", "llm_only", "both"):
        logger.warning("Unknown TRACE_MODE '%s', defaulting to 'both'", raw)
        return "both"
    return raw  # type: ignore[return-value]


def init_tracing(*, service_name: str = "agent") -> TracerProvider:
    """Initialise the global ``TracerProvider``.

    Adds a console exporter by default and, when an Application Insights
    connection string is present, an Azure Monitor exporter.  Also enables
    the ``AIInferenceInstrumentor`` so that OpenAI SDK calls produce
    ``gen_ai.*`` spans that the Foundry Tracing view recognises.

    Returns:
        The configured ``TracerProvider``.
    """
    global _provider  # noqa: PLW0603

    resource = Resource.create({"service.name": service_name})
    _provider = TracerProvider(resource=resource)

    # Console exporter – always enabled so local runs produce visible output.
    _provider.add_span_processor(SimpleSpanProcessor(ConsoleSpanExporter()))

    # Azure Monitor exporter – optional.
    ai_conn_str = os.getenv("APPLICATIONINSIGHTS_CONNECTION_STRING")
    if ai_conn_str:
        try:
            from azure.monitor.opentelemetry.exporter import (  # type: ignore[import-untyped]
                AzureMonitorTraceExporter,
            )

            exporter = AzureMonitorTraceExporter(connection_string=ai_conn_str)
            _provider.add_span_processor(BatchSpanProcessor(exporter))
            logger.info("Azure Monitor trace exporter enabled")
        except ImportError:
            logger.warning(
                "azure-monitor-opentelemetry-exporter not installed; "
                "skipping Azure Monitor export"
            )

    trace.set_tracer_provider(_provider)

    # Enable the Foundry / AI-Inference instrumentor so that OpenAI SDK
    # calls automatically produce gen_ai.* spans visible in the Foundry
    # Tracing view.
    try:
        from azure.ai.inference.tracing import AIInferenceInstrumentor  # type: ignore[import-untyped]

        AIInferenceInstrumentor().instrument()
        logger.info("AIInferenceInstrumentor enabled – gen_ai spans active")
    except Exception:  # noqa: BLE001
        logger.warning(
            "AIInferenceInstrumentor not available; "
            "Foundry Tracing view may not show gen_ai spans",
            exc_info=True,
        )

    return _provider


def shutdown_tracing() -> None:
    """Flush and shutdown the global ``TracerProvider``."""
    if _provider is not None:
        _provider.force_flush()
        _provider.shutdown()


def get_tracer() -> trace.Tracer:
    """Return a tracer scoped to this project."""
    return trace.get_tracer(_TRACER_NAME)


# ---------------------------------------------------------------------------
# Span helpers
# ---------------------------------------------------------------------------

@contextmanager
def start_span(
    name: str,
    attributes: dict[str, Any] | None = None,
    *,
    kind: trace.SpanKind = trace.SpanKind.INTERNAL,
) -> Generator[trace.Span, None, None]:
    """Context-manager that starts – and automatically ends – a span.

    Args:
        name: Human-readable span name (e.g. ``intent_classification``).
        attributes: Key/value pairs attached to the span.
        kind: OpenTelemetry span kind.

    Yields:
        The active ``Span`` so callers can add events or extra attributes.
    """
    tracer = get_tracer()
    with tracer.start_as_current_span(name, kind=kind) as span:
        if attributes:
            for key, value in attributes.items():
                if value is not None:
                    span.set_attribute(key, value)
        try:
            yield span
        except Exception as exc:
            span.set_status(StatusCode.ERROR, str(exc))
            span.record_exception(exc)
            raise


def should_trace_custom() -> bool:
    """Return ``True`` when custom step-level spans should be emitted."""
    mode = get_trace_mode()
    return mode in ("custom_only", "both")


def should_trace_llm() -> bool:
    """Return ``True`` when LLM-call-level spans should be emitted."""
    mode = get_trace_mode()
    return mode in ("llm_only", "both")
