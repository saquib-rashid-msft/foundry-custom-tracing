#!/usr/bin/env python3
"""Stubbed tool functions used by the agentic workflow.

Each tool is a deterministic local function that simulates an external
capability (database lookup, API call, etc.).  The functions accept and
return plain strings so they integrate easily with prompt chaining.
"""

from __future__ import annotations

import hashlib
import json
import logging

logger = logging.getLogger(__name__)


# ---------------------------------------------------------------------------
# Knowledge-base / entity lookup
# ---------------------------------------------------------------------------

_ENTITY_DB: dict[str, dict[str, str]] = {
    "contoso": {
        "full_name": "Contoso Ltd.",
        "domain": "enterprise software",
        "region": "North America",
    },
    "northwind": {
        "full_name": "Northwind Traders",
        "domain": "supply-chain logistics",
        "region": "Europe",
    },
    "adventure works": {
        "full_name": "Adventure Works Cycles",
        "domain": "outdoor recreation retail",
        "region": "Global",
    },
}


def lookup_entity(entity_name: str) -> str:
    """Look up an entity in the local knowledge base.

    Args:
        entity_name: Case-insensitive entity key.

    Returns:
        JSON-encoded entity record, or ``{"error": "not found"}``.
    """
    key = entity_name.strip().lower()
    record = _ENTITY_DB.get(key)
    if record:
        logger.debug("Entity found: %s", key)
        return json.dumps(record)
    return json.dumps({"error": f"Entity '{entity_name}' not found"})


# ---------------------------------------------------------------------------
# Calculator / deterministic tool
# ---------------------------------------------------------------------------

def calculate(expression: str) -> str:
    """Evaluate a simple arithmetic expression safely.

    Only supports ``+``, ``-``, ``*``, ``/``, parentheses, and numbers.

    Args:
        expression: The arithmetic expression string.

    Returns:
        The computed result as a string, or an error message.
    """
    allowed = set("0123456789+-*/.()")
    sanitised = expression.replace(" ", "")
    if not all(ch in allowed for ch in sanitised):
        return json.dumps({"error": "Unsupported characters in expression"})
    try:
        result = eval(sanitised, {"__builtins__": {}})  # noqa: S307
        return json.dumps({"result": result})
    except Exception as exc:
        return json.dumps({"error": str(exc)})


# ---------------------------------------------------------------------------
# Summariser (deterministic stub)
# ---------------------------------------------------------------------------

def summarise_text(text: str, *, max_words: int = 30) -> str:
    """Return a truncated summary of *text*.

    Args:
        text: Source text.
        max_words: Maximum word count for the summary.

    Returns:
        Truncated text with word count metadata.
    """
    words = text.split()
    truncated = " ".join(words[:max_words])
    if len(words) > max_words:
        truncated += " ..."
    return json.dumps({"summary": truncated, "original_words": len(words)})


# ---------------------------------------------------------------------------
# Fingerprinting (deterministic)
# ---------------------------------------------------------------------------

def fingerprint(data: str) -> str:
    """Return a short SHA-256 fingerprint of *data*.

    Args:
        data: Arbitrary string payload.

    Returns:
        JSON with ``hash`` (first 12 hex chars) and ``length``.
    """
    digest = hashlib.sha256(data.encode()).hexdigest()[:12]
    return json.dumps({"hash": digest, "length": len(data)})


# ---------------------------------------------------------------------------
# Tool registry (used by the planner)
# ---------------------------------------------------------------------------

TOOL_REGISTRY: dict[str, callable] = {
    "lookup_entity": lookup_entity,
    "calculate": calculate,
    "summarise_text": summarise_text,
    "fingerprint": fingerprint,
}


def execute_tool(tool_name: str, argument: str) -> str:
    """Dispatch to a registered tool by name.

    Args:
        tool_name: Key in ``TOOL_REGISTRY``.
        argument: Single string argument forwarded to the tool.

    Returns:
        Tool output string, or an error JSON if the tool is unknown.
    """
    func = TOOL_REGISTRY.get(tool_name)
    if func is None:
        return json.dumps({"error": f"Unknown tool: {tool_name}"})
    return func(argument)
