#!/usr/bin/env python3
"""Multi-step agentic workflow using LangGraph with dual-layer tracing.

The workflow models a simple natural-language query pipeline as a
:class:`langgraph.graph.StateGraph`:

1. **Intent classification** – determine what the user wants.
2. **Entity refinement** – disambiguate entities mentioned in the query.
3. **Planning** – decide which tool(s) to invoke.
4. **Tool execution** – call the selected tool(s).
5. **Response generation** – synthesise the final answer.

Each node is optionally wrapped in a *custom span* (when ``TRACE_MODE``
includes ``custom_only`` or ``both``).  LLM calls inside each node are
independently wrapped in *LLM-call spans* (when ``TRACE_MODE`` includes
``llm_only`` or ``both``).
"""

from __future__ import annotations

import json
import logging
import uuid
from dataclasses import dataclass, field
from operator import add
from typing import Annotated, Any, TypedDict

from langgraph.graph import END, START, StateGraph

from agent_app.llm import LLMResponse, call_llm
from agent_app.tools import execute_tool
from agent_app.tracing import should_trace_custom, start_span

logger = logging.getLogger(__name__)

AGENT_NAME = "agent"


# ---------------------------------------------------------------------------
# Data carriers
# ---------------------------------------------------------------------------

@dataclass
class WorkflowResult:
    """Aggregated result of a single workflow execution."""

    run_id: str
    trace_id: str | None = None
    query: str = ""
    intent: str = ""
    entities: list[str] = field(default_factory=list)
    plan: list[dict[str, str]] = field(default_factory=list)
    tool_outputs: list[str] = field(default_factory=list)
    response: str = ""
    spans_created: list[str] = field(default_factory=list)
    token_usage_captured: bool = False
    llm_calls: list[LLMResponse] = field(default_factory=list)


class WorkflowState(TypedDict, total=False):
    """Typed state flowing through the LangGraph state graph.

    Fields annotated with ``Annotated[list, add]`` use the *add* reducer
    so that each node can **append** items rather than replacing the list.
    """

    run_id: str
    query: str
    intent: str
    entities: list[str]
    plan: list[dict[str, str]]
    tool_outputs: list[str]
    response: str
    spans_created: Annotated[list[str], add]
    llm_calls: Annotated[list[LLMResponse], add]


# ---------------------------------------------------------------------------
# Step helpers (pure logic – no tracing)
# ---------------------------------------------------------------------------

def _step_intent_classification(query: str, run_id: str) -> tuple[str, LLMResponse]:
    """Classify the user intent from the raw query."""
    prompt = (
        "Classify the following user query into exactly one intent category "
        "(information_retrieval, calculation, entity_lookup, summarisation, unknown).\n\n"
        f"Query: {query}\n\n"
        "Respond with JSON: {\"intent\": \"<category>\"}"
    )
    resp = call_llm(prompt, run_id=run_id, step_name="intent_classification", agent_name=AGENT_NAME)
    try:
        data = json.loads(resp.text)
        intent = data.get("intent", "unknown")
    except (json.JSONDecodeError, TypeError):
        intent = "information_retrieval"
    return intent, resp


def _step_entity_refinement(query: str, run_id: str) -> tuple[list[str], LLMResponse]:
    """Extract and disambiguate entities from the query."""
    prompt = (
        "Extract all named entities from the following query. "
        "Return JSON: {\"entities\": [\"entity1\", ...]}\n\n"
        f"Query: {query}"
    )
    resp = call_llm(prompt, run_id=run_id, step_name="entity_refinement", agent_name=AGENT_NAME)
    try:
        data = json.loads(resp.text)
        entities = data.get("entities", [])
    except (json.JSONDecodeError, TypeError):
        entities = []
    return entities, resp


def _step_planning(
    intent: str,
    entities: list[str],
    run_id: str,
) -> tuple[list[dict[str, str]], LLMResponse]:
    """Decide which tools to invoke based on intent and entities."""
    prompt = (
        "Given the intent and entities below, produce an execution plan as a "
        "JSON array of steps: [{\"tool\": \"<tool_name>\", \"argument\": \"<arg>\"}].\n\n"
        "Available tools: lookup_entity, calculate, summarise_text, fingerprint.\n\n"
        f"Intent: {intent}\nEntities: {json.dumps(entities)}"
    )
    resp = call_llm(prompt, run_id=run_id, step_name="planner", agent_name=AGENT_NAME)
    try:
        plan = json.loads(resp.text)
        if not isinstance(plan, list):
            plan = [{"tool": "fingerprint", "argument": json.dumps(entities)}]
    except (json.JSONDecodeError, TypeError):
        plan = [{"tool": "fingerprint", "argument": json.dumps(entities)}]
    return plan, resp


def _step_tool_execution(
    plan: list[dict[str, str]],
    run_id: str,
) -> list[str]:
    """Execute each tool in the plan and collect outputs."""
    outputs: list[str] = []
    for step in plan:
        tool_name = step.get("tool", "fingerprint")
        argument = step.get("argument", "")
        result = execute_tool(tool_name, argument)
        outputs.append(result)
        logger.debug("[%s] tool=%s result=%s", run_id, tool_name, result)
    return outputs


def _step_response_generation(
    query: str,
    intent: str,
    tool_outputs: list[str],
    run_id: str,
) -> tuple[str, LLMResponse]:
    """Synthesise a user-facing response from tool outputs."""
    context = "\n".join(tool_outputs)
    prompt = (
        "Using the tool outputs below, write a concise answer to the user's query.\n\n"
        f"Query: {query}\nIntent: {intent}\n\nTool outputs:\n{context}"
    )
    resp = call_llm(prompt, run_id=run_id, step_name="response_generation", agent_name=AGENT_NAME)
    return resp.text, resp


# ---------------------------------------------------------------------------
# Span attribute builder
# ---------------------------------------------------------------------------

def _step_attrs(run_id: str, step_name: str) -> dict[str, Any]:
    """Build attributes dict for a custom workflow step span."""
    return {
        "run_id": run_id,
        "step_name": step_name,
        "agent_name": AGENT_NAME,
        "gen_ai.system": "az.ai.inference",
        "gen_ai.operation.name": "chat",
    }


# ---------------------------------------------------------------------------
# LangGraph node functions
# ---------------------------------------------------------------------------

def node_intent_classification(state: WorkflowState) -> dict[str, Any]:
    """LangGraph node: classify user intent."""
    query, run_id = state["query"], state["run_id"]

    if should_trace_custom():
        with start_span("intent_classification", _step_attrs(run_id, "intent_classification")):
            intent, llm_resp = _step_intent_classification(query, run_id)
            return {"intent": intent, "llm_calls": [llm_resp], "spans_created": ["intent_classification"]}

    intent, llm_resp = _step_intent_classification(query, run_id)
    return {"intent": intent, "llm_calls": [llm_resp]}


def node_entity_refinement(state: WorkflowState) -> dict[str, Any]:
    """LangGraph node: extract and disambiguate entities."""
    query, run_id = state["query"], state["run_id"]

    if should_trace_custom():
        with start_span("entity_refinement", _step_attrs(run_id, "entity_refinement")):
            entities, llm_resp = _step_entity_refinement(query, run_id)
            return {"entities": entities, "llm_calls": [llm_resp], "spans_created": ["entity_refinement"]}

    entities, llm_resp = _step_entity_refinement(query, run_id)
    return {"entities": entities, "llm_calls": [llm_resp]}


def node_planning(state: WorkflowState) -> dict[str, Any]:
    """LangGraph node: decide which tools to invoke."""
    intent, entities, run_id = state["intent"], state["entities"], state["run_id"]

    if should_trace_custom():
        with start_span("planner", _step_attrs(run_id, "planner")):
            plan, llm_resp = _step_planning(intent, entities, run_id)
            return {"plan": plan, "llm_calls": [llm_resp], "spans_created": ["planner"]}

    plan, llm_resp = _step_planning(intent, entities, run_id)
    return {"plan": plan, "llm_calls": [llm_resp]}


def node_tool_execution(state: WorkflowState) -> dict[str, Any]:
    """LangGraph node: execute planned tools (no LLM call)."""
    plan, run_id = state["plan"], state["run_id"]

    if should_trace_custom():
        with start_span("tool_exec", _step_attrs(run_id, "tool_exec")):
            tool_outputs = _step_tool_execution(plan, run_id)
            return {"tool_outputs": tool_outputs, "spans_created": ["tool_exec"]}

    tool_outputs = _step_tool_execution(plan, run_id)
    return {"tool_outputs": tool_outputs}


def node_response_generation(state: WorkflowState) -> dict[str, Any]:
    """LangGraph node: synthesise the final answer."""
    query, intent = state["query"], state["intent"]
    tool_outputs, run_id = state["tool_outputs"], state["run_id"]

    if should_trace_custom():
        with start_span("response_generation", _step_attrs(run_id, "response_generation")):
            response, llm_resp = _step_response_generation(query, intent, tool_outputs, run_id)
            return {"response": response, "llm_calls": [llm_resp], "spans_created": ["response_generation"]}

    response, llm_resp = _step_response_generation(query, intent, tool_outputs, run_id)
    return {"response": response, "llm_calls": [llm_resp]}


# ---------------------------------------------------------------------------
# Graph construction
# ---------------------------------------------------------------------------

def build_graph() -> Any:
    """Build and compile the LangGraph workflow graph.

    Returns:
        A compiled ``StateGraph`` ready for invocation.
    """
    graph = StateGraph(WorkflowState)

    graph.add_node("intent_classification", node_intent_classification)
    graph.add_node("entity_refinement", node_entity_refinement)
    graph.add_node("planner", node_planning)
    graph.add_node("tool_exec", node_tool_execution)
    graph.add_node("response_generation", node_response_generation)

    graph.add_edge(START, "intent_classification")
    graph.add_edge("intent_classification", "entity_refinement")
    graph.add_edge("entity_refinement", "planner")
    graph.add_edge("planner", "tool_exec")
    graph.add_edge("tool_exec", "response_generation")
    graph.add_edge("response_generation", END)

    return graph.compile()


# Module-level compiled graph – reusable across invocations.
_compiled_graph = build_graph()


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

def run_workflow(query: str, *, run_id: str | None = None) -> WorkflowResult:
    """Execute the full 5-step agentic workflow via LangGraph.

    Args:
        query: The user's natural-language query.
        run_id: Optional correlation id; generated if omitted.

    Returns:
        A ``WorkflowResult`` summarising spans, token usage, and outputs.
    """
    if run_id is None:
        run_id = uuid.uuid4().hex[:8]

    use_custom = should_trace_custom()

    initial_state: WorkflowState = {
        "run_id": run_id,
        "query": query,
        "intent": "",
        "entities": [],
        "plan": [],
        "tool_outputs": [],
        "response": "",
        "spans_created": [],
        "llm_calls": [],
    }

    orchestrator_attrs: dict[str, Any] = {
        "run_id": run_id,
        "user_query": query,
        "agent_name": AGENT_NAME,
        "gen_ai.system": "az.ai.inference",
        "gen_ai.operation.name": "chat",
    }

    trace_id: str | None = None
    orchestrator_spans: list[str] = []

    if use_custom:
        with start_span("orchestrator", orchestrator_attrs) as orch_span:
            orchestrator_spans.append("orchestrator")
            final_state = _compiled_graph.invoke(initial_state)
            ctx = orch_span.get_span_context()
            if ctx and ctx.trace_id:
                trace_id = format(ctx.trace_id, "032x")
    else:
        final_state = _compiled_graph.invoke(initial_state)

    all_spans = orchestrator_spans + final_state.get("spans_created", [])
    llm_calls = final_state.get("llm_calls", [])

    result = WorkflowResult(
        run_id=run_id,
        trace_id=trace_id,
        query=query,
        intent=final_state.get("intent", ""),
        entities=final_state.get("entities", []),
        plan=final_state.get("plan", []),
        tool_outputs=final_state.get("tool_outputs", []),
        response=final_state.get("response", ""),
        spans_created=all_spans,
        llm_calls=llm_calls,
    )

    result.token_usage_captured = any(
        r.total_tokens is not None and r.total_tokens > 0 for r in result.llm_calls
    )

    return result
