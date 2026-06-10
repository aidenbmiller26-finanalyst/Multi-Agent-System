"""Central configuration for the multi-agent research system.

Values are read once at import time. The Anthropic SDK resolves the API key
from the environment (ANTHROPIC_API_KEY) on its own; we never read or store it
here.
"""
from __future__ import annotations

import os
from dataclasses import dataclass

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv is optional; env vars still work without it
    pass


@dataclass(frozen=True)
class Config:
    # Default to the latest, most capable Claude model. See claude-api skill.
    model: str = os.environ.get("MAS_MODEL", "claude-opus-4-8")

    # Effort governs thinking depth + token spend. "high" is the sweet spot for
    # this kind of analysis work; bump to "xhigh"/"max" for harder briefings.
    effort: str = os.environ.get("MAS_EFFORT", "high")

    # How many times the planner will bounce bad research back to the researcher
    # before giving up and proceeding with what it has.
    max_retries: int = int(os.environ.get("MAS_MAX_RETRIES", "2"))

    # max_tokens ceilings per agent. Researcher needs room for tool-heavy turns;
    # the synthesizer writes a long-form briefing.
    planner_max_tokens: int = 8_000
    researcher_max_tokens: int = 16_000
    synthesizer_max_tokens: int = 16_000

    # Cap on server-side search/fetch iterations the researcher may run per turn.
    research_max_tool_uses: int = 12

    # Where run logs are written (one timestamped subdirectory per run).
    logs_dir: str = os.environ.get("MAS_LOGS_DIR", "logs")


CONFIG = Config()
