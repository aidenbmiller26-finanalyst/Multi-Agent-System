"""The shared graph state passed between agents.

LangGraph threads a single dict-like state through every node. Each node reads
the fields it needs and returns a partial update, which LangGraph merges in.
Keeping the state explicit and flat is what makes the transitions visible.
"""
from __future__ import annotations

from typing import List, Optional, TypedDict

from pydantic import BaseModel, Field


class ResearchTask(BaseModel):
    """One unit of work the researcher must complete."""

    id: str = Field(..., description="Short stable id, e.g. 'r1'.")
    question: str = Field(..., description="The specific question to answer.")
    rationale: str = Field(..., description="Why this matters for the briefing.")


class Plan(BaseModel):
    """The planner's decomposition of the user's request."""

    subject: str = Field(..., description="The company/product under analysis.")
    competitors: List[str] = Field(
        default_factory=list, description="Competitors to compare against."
    )
    tasks: List[ResearchTask] = Field(
        ..., description="Ordered research tasks covering the request."
    )
    success_criteria: List[str] = Field(
        ..., description="Checkable criteria the final briefing must satisfy."
    )


class Validation(BaseModel):
    """The planner's verdict on returned research."""

    passed: bool = Field(..., description="True if the research is good enough to synthesize.")
    feedback: str = Field(
        ..., description="What is missing or wrong; actionable guidance for a retry."
    )
    unmet_criteria: List[str] = Field(
        default_factory=list, description="success_criteria not yet satisfied."
    )


class GraphState(TypedDict, total=False):
    # Inputs
    request: str
    max_retries: int

    # Planner output
    plan: dict  # serialized Plan

    # Researcher output
    dossier: str  # the researcher's written findings
    sources: List[dict]  # [{title, url}] collected from tool results

    # Validation loop
    validation: dict  # serialized Validation
    retry_count: int

    # Final output
    briefing: str
