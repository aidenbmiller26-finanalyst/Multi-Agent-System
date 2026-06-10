"""Synthesizer agent.

Turns the validated research dossier into a polished competitive-research
financial briefing. It does no web access of its own — it works strictly from the
researcher's findings so that every claim is traceable to a consulted source.
"""
from __future__ import annotations

from config import CONFIG
from llm import client
from logging_util import RunLogger
from state import GraphState, Plan

AGENT = "synthesizer"

_SYSTEM = """You are the synthesis agent in a competitive-research financial analysis \
pipeline. You write the final briefing from the researcher's dossier. Do not invent \
facts or sources beyond what the dossier provides; if something is missing, say so \
explicitly rather than filling it in.

Write a professional briefing in Markdown with these sections:
1. Executive Summary — 4-6 sentences a busy executive can read first.
2. Company Overview — what the subject does, business model, stage/scale.
3. Financial Profile — funding, revenue, valuation, growth signals (with figures \
where the dossier has them).
4. Competitive Landscape — a comparison of the subject vs. each key competitor, \
including a Markdown table contrasting positioning/strengths/weaknesses.
5. Strategic Moves & Trajectory — recent developments and where the company is headed.
6. Risks & Open Questions — material risks plus anything the research could not verify.
7. Sources — bulleted list of the URLs the analysis rests on.

Keep claims tied to the dossier's evidence. Be specific and analytical, not generic."""


def synthesize(state: GraphState, logger: RunLogger) -> GraphState:
    plan = Plan(**state["plan"])
    dossier = state.get("dossier", "")
    sources = state.get("sources", [])
    validation = state.get("validation", {})
    logger.node_input(
        AGENT,
        {
            "subject": plan.subject,
            "dossier_chars": len(dossier),
            "source_count": len(sources),
            "validation_passed": validation.get("passed"),
        },
    )

    source_list = "\n".join(f"- {s.get('url')}" for s in sources if s.get("url"))
    caveat = ""
    if validation and not validation.get("passed", True):
        # Proceeding despite imperfect research (retries exhausted) — be honest.
        caveat = (
            "\n\nNOTE: research review did not fully pass. Unmet items: "
            f"{', '.join(validation.get('unmet_criteria', [])) or 'see feedback'}. "
            "Reflect these gaps honestly in 'Risks & Open Questions'."
        )

    user = (
        f"SUBJECT: {plan.subject}\nCOMPETITORS: {', '.join(plan.competitors)}\n\n"
        f"SUCCESS CRITERIA TO HONOR:\n" + "\n".join(f"- {c}" for c in plan.success_criteria)
        + f"\n\nRESEARCH DOSSIER:\n{dossier}\n\n"
        f"CONSULTED SOURCES:\n{source_list or '(none captured)'}" + caveat
    )
    messages = [{"role": "user", "content": user}]
    logger.llm_request(AGENT, CONFIG.model, _SYSTEM, messages)

    # Stream the long-form briefing to stay under HTTP timeouts on large outputs.
    with client().messages.stream(
        model=CONFIG.model,
        max_tokens=CONFIG.synthesizer_max_tokens,
        thinking={"type": "adaptive"},
        output_config={"effort": CONFIG.effort},
        system=_SYSTEM,
        messages=messages,
    ) as stream:
        response = stream.get_final_message()
    logger.llm_response(AGENT, response)

    briefing = "\n".join(
        getattr(b, "text", "") for b in response.content if getattr(b, "type", None) == "text"
    ).strip()
    logger.node_output(AGENT, {"briefing_chars": len(briefing)})
    return {"briefing": briefing}
