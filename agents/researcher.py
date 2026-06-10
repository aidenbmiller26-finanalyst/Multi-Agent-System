"""Researcher agent.

Runs an agentic loop with Anthropic's server-side ``web_search`` and
``web_fetch`` tools. The model issues searches and fetches; Anthropic executes
them and returns results with citations. We drive the loop, handle ``pause_turn``
(the server-side tool-iteration limit), log every tool call, and collect the
cited sources.

Output is a written dossier answering the plan's tasks, plus a structured list of
the sources that were actually consulted.
"""
from __future__ import annotations

from typing import List

from config import CONFIG
from llm import client
from logging_util import RunLogger
from state import GraphState, Plan

AGENT = "researcher"

_SYSTEM = """You are the research agent in a competitive-research financial analysis \
pipeline. You have two tools: web_search (find sources) and web_fetch (read a \
specific URL in full). Use them aggressively.

Method:
1. Work through every research task in the plan. For each, search, then fetch the \
most authoritative sources to get specifics (figures, dates, quotes).
2. Prefer primary and reputable sources: company sites, filings, funding databases, \
established financial/tech press. Corroborate important claims across sources.
3. Capture concrete facts: revenue/funding numbers, valuations, headcount, market \
share, pricing, launch dates, named competitors and how they differ.

Then write a DOSSIER — not the final briefing, but a thorough, well-organized set of \
findings the synthesizer can turn into one. Structure it by research task. For every \
non-obvious claim, cite the source inline as "(Source name — URL)". End with a \
"Sources" section listing each URL you relied on. Flag anything you could not verify \
rather than guessing.

If you are given reviewer feedback from a previous attempt, treat addressing it as \
your top priority."""


def _tools() -> list:
    return [
        {
            "type": "web_search_20260209",
            "name": "web_search",
            "max_uses": CONFIG.research_max_tool_uses,
        },
        {
            "type": "web_fetch_20260209",
            "name": "web_fetch",
            "max_uses": CONFIG.research_max_tool_uses,
        },
    ]


def _build_prompt(state: GraphState) -> str:
    plan = Plan(**state["plan"])
    tasks = "\n".join(
        f"- [{t.id}] {t.question}\n      (why: {t.rationale})" for t in plan.tasks
    )
    criteria = "\n".join(f"- {c}" for c in plan.success_criteria)
    prompt = (
        f"SUBJECT: {plan.subject}\n"
        f"COMPETITORS TO COMPARE: {', '.join(plan.competitors) or 'identify the key ones'}\n\n"
        f"RESEARCH TASKS:\n{tasks}\n\n"
        f"SUCCESS CRITERIA (the briefing must satisfy these):\n{criteria}\n"
    )

    # On a retry, prepend the planner's feedback so the researcher fixes the gaps.
    validation = state.get("validation")
    if validation and not validation.get("passed", True):
        prompt = (
            "REVIEWER FEEDBACK FROM YOUR PREVIOUS ATTEMPT — address this first:\n"
            f"{validation.get('feedback', '')}\n"
            f"Unmet criteria: {', '.join(validation.get('unmet_criteria', []))}\n\n"
            "Your earlier dossier is below; revise and extend it.\n\n"
            f"PREVIOUS DOSSIER:\n{state.get('dossier', '')}\n\n"
            "----\n\n" + prompt
        )
    return prompt


def _collect_sources(response, sources: List[dict], logger: RunLogger) -> None:
    """Pull web_search/web_fetch tool activity out of a response and log it."""
    for block in getattr(response, "content", []) or []:
        btype = getattr(block, "type", None)
        if btype == "server_tool_use":
            logger.tool_call(AGENT, getattr(block, "name", "?"), getattr(block, "input", None))
        elif btype == "web_search_tool_result":
            content = getattr(block, "content", None) or []
            found = [
                {"title": getattr(i, "title", None), "url": getattr(i, "url", None)}
                for i in content
                if getattr(i, "url", None)
            ]
            logger.tool_result(AGENT, "web_search", found)
            sources.extend(found)
        elif btype == "web_fetch_tool_result":
            content = getattr(block, "content", None)
            url = getattr(content, "url", None) or getattr(block, "url", None)
            logger.tool_result(AGENT, "web_fetch", {"url": url})
            if url:
                sources.append({"title": None, "url": url})


def _final_text(response) -> str:
    return "\n".join(
        getattr(b, "text", "") for b in getattr(response, "content", []) if getattr(b, "type", None) == "text"
    ).strip()


def research(state: GraphState, logger: RunLogger) -> GraphState:
    retry_count = state.get("retry_count", 0)
    logger.node_input(AGENT, {"retry_count": retry_count})

    prompt = _build_prompt(state)
    messages = [{"role": "user", "content": prompt}]
    tools = _tools()
    sources: List[dict] = []

    logger.llm_request(
        AGENT, CONFIG.model, _SYSTEM, messages, tools=[t["name"] for t in tools]
    )

    # Agentic loop: server-side tools can pause the turn when they hit their
    # iteration limit; re-send to let the model continue.
    max_continuations = 6
    response = None
    for _ in range(max_continuations):
        response = client().messages.create(
            model=CONFIG.model,
            max_tokens=CONFIG.researcher_max_tokens,
            thinking={"type": "adaptive"},
            output_config={"effort": CONFIG.effort},
            system=_SYSTEM,
            messages=messages,
            tools=tools,
        )
        logger.llm_response(AGENT, response)
        _collect_sources(response, sources, logger)

        if response.stop_reason != "pause_turn":
            break
        # Resume: append the paused assistant turn and call again.
        messages.append({"role": "assistant", "content": response.content})

    dossier = _final_text(response) if response else ""

    # De-duplicate sources by URL, preserving first-seen order.
    seen, unique = set(), []
    for s in sources:
        if s["url"] and s["url"] not in seen:
            seen.add(s["url"])
            unique.append(s)

    logger.node_output(
        AGENT, {"dossier_chars": len(dossier), "source_count": len(unique)}
    )
    return {"dossier": dossier, "sources": unique}
