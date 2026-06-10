"""CLI entry point for the competitive-research financial analysis tool.

Usage:
    python main.py "Analyze Ramp's position in the corporate spend-management market"
    python main.py            # prompts for the request interactively

Writes a full run trace to logs/<timestamp>/ and the final briefing to
logs/<timestamp>/briefing.md (also printed to stdout).
"""
from __future__ import annotations

import os
import sys

from config import CONFIG
from graph import build_graph
from logging_util import RunLogger
from state import GraphState


def run(request: str) -> str:
    logger = RunLogger(CONFIG.logs_dir)
    logger.log(
        "system",
        "config",
        {"model": CONFIG.model, "effort": CONFIG.effort, "max_retries": CONFIG.max_retries},
    )

    app = build_graph(logger)
    initial: GraphState = {"request": request, "max_retries": CONFIG.max_retries}

    # A generous recursion cap: plan + (research+validate)*(retries+1) + synthesize.
    recursion_limit = 6 + 2 * (CONFIG.max_retries + 1)
    final_state = app.invoke(initial, config={"recursion_limit": recursion_limit})

    briefing = final_state.get("briefing", "")
    out_path = os.path.join(logger.dir, "briefing.md")
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(briefing + "\n")
    logger.log("system", "run_complete", {"briefing_path": out_path})

    print("\n" + "=" * 80, flush=True)
    print(briefing, flush=True)
    print("=" * 80, flush=True)
    print(f"\nFull trace: {logger.dir}\nBriefing:   {out_path}", flush=True)
    return briefing


def main() -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key, "
            "or export it in your shell."
        )

    if len(sys.argv) > 1:
        request = " ".join(sys.argv[1:])
    else:
        request = input("Research request: ").strip()
    if not request:
        sys.exit("No request provided.")

    run(request)


if __name__ == "__main__":
    main()
