"""Planner agent.

Two responsibilities, each its own graph node:

  * ``decompose`` — turn the user's request into a structured research plan.
  * ``validate``  — judge the researcher's output against that plan, and decide
    whether to accept it or bounce it back for another pass.

Both use structured outputs (``messages.parse``) so the rest of the graph gets
validated Pydantic objects rather than free text.
"""
from __future__ import annotations

from config import CONFIG
from llm import client
from logging_util import RunLogger
from state import GraphState, Plan, Validation

AGENT = "planner"

_DECOMPOSE_SYSTEM = """You are the planning agent in a competitive-research financial \
analysis pipeline. Your job is to decompose a research request into a concrete, \
checkable plan that a downstream researcher (who has web search and URL fetch) and a \
synthesizer (who writes the final briefing) can execute.

Produce:
- subject: the primary company or product under analysis.
- competitors: the most relevant competitors to compare against (infer them if the \
user did not name any).
- tasks: 4-8 specific, independently answerable research questions. Cover business \
model, financials/funding, product & positioning, market share/traction, recent \
strategic moves, and key risks. Each task needs a one-line rationale.
- success_criteria: concrete, verifiable conditions the final briefing must meet \
(e.g. "names at least 3 competitors with a positioning contrast", "cites recent \
funding or revenue figures with sources"). These are what you will later grade the \
research against, so make them checkable, not vague."""

_VALIDATE_SYSTEM = """You are the planning agent acting as a quality gate. You are \
given the original plan (tasks + success_criteria) and the researcher's dossier. \
Decide whether the dossier is good enough to hand to the synthesizer.

Judge against the success_criteria and the tasks. Be strict but fair:
- passed = true only if every success criterion is substantively met and the tasks \
are answered with sourced, specific facts (not hand-waving).
- If passed = false, give concrete, actionable feedback the researcher can act on in \
one more pass, and list which success_criteria are unmet.
- Missing sources, vague claims with no figures, or skipped tasks are grounds to fail."""


def decompose(state: GraphState, logger: RunLogger) -> GraphState:
    request = state["request"]
    logger.node_input(AGENT, {"phase": "decompose", "request": request})

    messages = [{"role": "user", "content": f"Research request:\n\n{request}"}]
    logger.llm_request(
        AGENT, CONFIG.model, _DECOMPOSE_SYSTEM, messages, phase="decompose"
    )

    response = client().messages.parse(
        model=CONFIG.model,
        max_tokens=CONFIG.planner_max_tokens,
        thinking={"type": "adaptive"},
        output_config={"effort": CONFIG.effort},
        system=_DECOMPOSE_SYSTEM,
        messages=messages,
        output_format=Plan,
    )
    logger.llm_response(AGENT, response)

    plan: Plan = response.parsed_output
    logger.node_output(
        AGENT,
        {
            "phase": "decompose",
            "subject": plan.subject,
            "competitors": plan.competitors,
            "task_count": len(plan.tasks),
            "success_criteria": plan.success_criteria,
        },
    )
    return {"plan": plan.model_dump(), "retry_count": 0}


def validate(state: GraphState, logger: RunLogger) -> GraphState:
    plan = Plan(**state["plan"])
    dossier = state.get("dossier", "")
    retry_count = state.get("retry_count", 0)
    logger.node_input(
        AGENT,
        {"phase": "validate", "retry_count": retry_count, "dossier_chars": len(dossier)},
    )

    tasks_block = "\n".join(f"- [{t.id}] {t.question}" for t in plan.tasks)
    criteria_block = "\n".join(f"- {c}" for c in plan.success_criteria)
    user = (
        f"PLAN\nSubject: {plan.subject}\nCompetitors: {', '.join(plan.competitors)}\n\n"
        f"Tasks:\n{tasks_block}\n\nSuccess criteria:\n{criteria_block}\n\n"
        f"RESEARCHER DOSSIER\n{dossier}"
    )
    messages = [{"role": "user", "content": user}]
    logger.llm_request(
        AGENT, CONFIG.model, _VALIDATE_SYSTEM, messages, phase="validate"
    )

    response = client().messages.parse(
        model=CONFIG.model,
        max_tokens=CONFIG.planner_max_tokens,
        thinking={"type": "adaptive"},
        output_config={"effort": CONFIG.effort},
        system=_VALIDATE_SYSTEM,
        messages=messages,
        output_format=Validation,
    )
    logger.llm_response(AGENT, response)

    verdict: Validation = response.parsed_output
    logger.node_output(
        AGENT,
        {
            "phase": "validate",
            "passed": verdict.passed,
            "unmet_criteria": verdict.unmet_criteria,
            "feedback": verdict.feedback,
        },
    )
    return {"validation": verdict.model_dump()}
