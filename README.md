---
title: "Custom Tracing – Azure AI Foundry Observability Repro"
description: "Minimal reproducible project investigating token-usage visibility in Azure AI Foundry when using custom tracing spans vs LLM-call-level tracing."
ms.date: 2026-02-20
---

## Overview

This project reproduces a known observability gap in Azure AI Foundry agents:

- **Custom spans** (wrapping each workflow step) appear in traces with meaningful names
  but do **not** surface token-usage metrics.
- **LLM-call-level spans** (auto-instrumented at the SDK boundary) **do** report
  token usage, but all calls collapse under a single orchestrator span, losing
  per-step granularity.

The workflow models a 5-step agentic pipeline:

1. Intent classification
2. Entity refinement
3. Planning
4. Tool execution
5. Response generation

## Prerequisites

- Python 3.11+
- [uv](https://docs.astral.sh/uv/) (recommended) **or** pip
- *(Optional)* An Azure OpenAI deployment for live LLM calls.
  Without credentials the project falls back to a deterministic stub.
- *(Optional)* An Application Insights resource for Azure Monitor export.

## Setup

```bash
# Clone
git clone <repo-url> && cd custom_tracing

# Create environment and install
uv venv .venv
source .venv/bin/activate   # Linux/macOS
# .venv\Scripts\Activate.ps1  # Windows PowerShell
uv sync

# Copy and fill in secrets (optional – stub works without them)
cp .env.example .env
```

## Running

```bash
# Default: TRACE_MODE=both, 10 concurrent runs
python -m agent_app.main

# Custom-span-only mode
python -m agent_app.main --trace-mode custom_only

# LLM-call-only mode
python -m agent_app.main --trace-mode llm_only

# Fewer concurrent runs, verbose logging
python -m agent_app.main --concurrency 3 -v
```

### Environment variables

| Variable | Default | Purpose |
|---|---|---|
| `TRACE_MODE` | `both` | `custom_only`, `llm_only`, or `both` |
| `AZURE_OPENAI_ENDPOINT` | *(none)* | Azure OpenAI resource URL |
| `AZURE_OPENAI_API_KEY` | *(none)* | API key (or omit for DefaultAzureCredential) |
| `AZURE_OPENAI_DEPLOYMENT` | `gpt-4o` | Model deployment name |
| `AZURE_OPENAI_API_VERSION` | `2024-12-01-preview` | API version |
| `APPLICATIONINSIGHTS_CONNECTION_STRING` | *(none)* | Azure Monitor export |

## What to observe

Run each mode and compare the output summary table:

| Mode | Custom spans visible? | Token usage shown? | Granularity preserved? |
|---|---|---|---|
| `custom_only` | Yes | **No** (expected repro) | Yes |
| `llm_only` | No | **Yes** | **No** – calls grouped under orchestrator |
| `both` | Yes | Yes (on LLM spans only) | Partial – custom spans exist but token data lives on LLM child spans |

## Project structure

```text
custom_tracing/
├── agent_app/
│   ├── __init__.py
│   ├── main.py          # CLI entrypoint + async concurrency runner
│   ├── workflow.py       # 5-step agentic pipeline
│   ├── tracing.py        # OTel setup, span helpers, mode switching
│   ├── llm.py            # LLM call wrapper with token-usage capture
│   └── tools.py          # Stubbed tool functions
├── tests/
│   └── test_workflow.py  # Concurrency and span-parenting tests
├── pyproject.toml
├── .env.example
├── notes.md              # Detailed analysis mapping repro → real scenario
└── README.md
```

## Tests

```bash
pytest tests/ -v
```
