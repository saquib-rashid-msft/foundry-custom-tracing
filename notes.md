---
title: "Notes – Token Usage vs Custom Spans in Azure AI Foundry"
description: "Analysis of how this repro maps to the real-world observability gap in Azure AI Foundry agent tracing."
ms.date: 2026-02-20
---

## The problem

Azure AI Foundry (and the underlying Azure Monitor / Application Insights
integration) surfaces token-usage metrics **only** when spans are emitted at
the LLM-SDK boundary — i.e., the auto-instrumented spans that the OpenAI or
Azure OpenAI SDK produces.  When developers add **custom OpenTelemetry spans**
around higher-level workflow steps (intent classification, planning, tool
execution, etc.), those spans:

1. **Do appear** in the trace waterfall with the correct names and hierarchy.
2. **Do NOT carry token-usage attributes**, because the Foundry exporter /
   ingestion pipeline only looks for usage data on spans whose `span.kind` and
   attribute schema match the auto-instrumented LLM pattern.

### Consequence

Developers face a trade-off:

| Approach | Span names meaningful? | Token usage visible? | Per-step attribution? |
|---|---|---|---|
| Custom spans only | Yes | **No** | Yes (but useless without cost data) |
| LLM-call-level spans only | No — all calls land under one orchestrator | **Yes** | **No** |
| Both layers | Yes (custom) + generic (LLM) | Yes (on LLM child spans) | Partial — must mentally join custom parent ↔ LLM child |

## How this repro maps to the real scenario

### Custom spans (`TRACE_MODE=custom_only`)

Each workflow step (`intent_classification`, `entity_refinement`, `planner`,
`tool_exec`, `response_generation`) is wrapped in a manually created
OpenTelemetry span via `start_span()`.  Inside those spans the LLM is called
**without** an additional inner span, so the only spans visible are the custom
ones.

- **Expected in Foundry UI:** spans show up with correct names.
- **Expected token usage:** **None** — the Foundry ingestion does not recognise
  these as LLM spans, so `prompt_tokens`, `completion_tokens`, etc. are absent
  from the metrics panel even though the raw attributes are on the span.

### LLM-call-level spans (`TRACE_MODE=llm_only`)

Custom workflow spans are suppressed.  Only the `llm_call.<step>` spans inside
`call_llm()` are emitted.  These carry the standard `llm.usage.*` attributes.

- **Expected in Foundry UI:** spans show up but are **not** nested under
  descriptive workflow-step parents.  They all appear as siblings under the
  process / root span (or under a single orchestrator if one is created).
- **Expected token usage:** **Yes** — because the span schema matches what
  Foundry expects.

### Both layers (`TRACE_MODE=both`)

Both custom step spans **and** LLM-call spans are emitted.  The LLM-call span
becomes a child of the custom step span.

- **Expected in Foundry UI:** the hierarchy is correct (orchestrator → step →
  llm_call), but token usage only appears on the inner `llm_call.*` span.  The
  outer custom span still shows **no** aggregated token usage.
- **Granularity gap:** a developer looking at the `intent_classification` span
  in the Foundry Token Usage panel sees nothing; they must drill into the child
  `llm_call.intent_classification` span to find token counts.  In a complex
  graph with dozens of steps this is impractical.

## Concurrency test

The repro launches 10 parallel runs (each with a unique `run_id`) via
`asyncio`.  This validates:

- **Trace separation** — each run should produce an independent trace ID.
- **Span parenting** — child spans must be attributed to the correct parent
  within each run, not cross-contaminated across concurrent executions.
- The console output summary confirms both properties.

## Desired fix / feature request

Foundry should:

1. **Propagate `llm.usage.*` attributes up** to parent spans that are tagged
   with a recognised agent/step semantic (e.g., `gen_ai.operation.name`).
2. Or **aggregate child token usage** in the Token Usage panel when the parent
   span is a custom span with known children that carry usage data.
3. At minimum, **display raw span attributes** in the metrics panel rather than
   only attributes that match a hard-coded schema.

## Reproducing

```bash
# Compare outputs across modes
TRACE_MODE=custom_only  python -m agent_app.main --concurrency 3
TRACE_MODE=llm_only     python -m agent_app.main --concurrency 3
TRACE_MODE=both         python -m agent_app.main --concurrency 3
```

Look at the summary line `token usage: YES/NO` for each run and the per-LLM
breakdown to confirm the gap.
