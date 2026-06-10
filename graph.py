"""LangGraph assembly.

The graph makes the control flow explicit:

    START → plan → research → validate ─(pass | retries exhausted)→ synthesize → END
                       ▲                          │
                       └──────────(fail)──────────┘

Every node is a thin wrapper that injects the run logger and delegates to an
agent function. The conditional edge after ``validate`` is the planner's
retry-on-bad-output loop.
"""
from __future__ import annotations

from functools import partial

from langgraph.graph import END, START, StateGraph

from agents import planner, researcher, synthesizer
from logging_util import RunLogger
from state import GraphState

GRAPH = "graph"


def _route_after_validation(state: GraphState, logger: RunLogger) -> str:
    """Decide whether to retry research or move on to synthesis."""
    validation = state.get("validation", {})
    passed = validation.get("passed", False)
    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 0)

    if passed:
        decision = "synthesize"
    elif retry_count < max_retries:
        decision = "retry"
    else:
        decision = "synthesize"  # give up retrying; synthesize with caveats

    logger.log(
        GRAPH,
        "route",
        {
            "after": "validate",
            "passed": passed,
            "retry_count": retry_count,
            "max_retries": max_retries,
            "decision": decision,
        },
    )
    return decision


def _research_node(state: GraphState, logger: RunLogger) -> GraphState:
    """Run research, bumping the retry counter when this is a re-attempt."""
    update = researcher.research(state, logger)
    # Count a retry whenever we re-enter research after a failed validation.
    validation = state.get("validation")
    if validation is not None and not validation.get("passed", True):
        update["retry_count"] = state.get("retry_count", 0) + 1
    return update


def build_graph(logger: RunLogger):
    builder = StateGraph(GraphState)

    builder.add_node("plan", partial(planner.decompose, logger=logger))
    builder.add_node("research", partial(_research_node, logger=logger))
    builder.add_node("validate", partial(planner.validate, logger=logger))
    builder.add_node("synthesize", partial(synthesizer.synthesize, logger=logger))

    builder.add_edge(START, "plan")
    builder.add_edge("plan", "research")
    builder.add_edge("research", "validate")
    builder.add_conditional_edges(
        "validate",
        partial(_route_after_validation, logger=logger),
        {"retry": "research", "synthesize": "synthesize"},
    )
    builder.add_edge("synthesize", END)

    return builder.compile()
