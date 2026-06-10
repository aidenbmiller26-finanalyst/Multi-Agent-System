"""MCP server exposing the multi-agent research pipeline to the Claude desktop app.

Registers one tool, ``competitive_research``, which runs the full
plan -> research -> validate -> synthesize pipeline and returns the briefing as
Markdown. Communicates over stdio (JSON-RPC), so it is launched by Claude
Desktop via ``claude_desktop_config.json``.

Requires the official MCP SDK, which needs Python >= 3.10 — install it in a
dedicated venv (see requirements-mcp.txt / README), separate from the project's
3.9 venv:

    python3.12 -m venv .venv-mcp
    .venv-mcp/bin/pip install -r requirements-mcp.txt
    .venv-mcp/bin/mcp dev mcp_server.py    # test in the MCP Inspector

IMPORTANT: over stdio, stdout *is* the JSON-RPC channel. The tool therefore must
never write to stdout. We run the graph directly (not main.run, which prints the
briefing) and build the RunLogger with echo=False; trace lines are forwarded to
the client as MCP log messages via ctx.info instead.
"""
from __future__ import annotations

import os
import queue
import threading

import anyio
from mcp.server.fastmcp import Context, FastMCP

from config import CONFIG
from graph import build_graph
from logging_util import RunLogger
from state import GraphState

mcp = FastMCP("competitive-research")

# Trace events worth surfacing to the desktop client (the rest is in the log dir).
_FORWARD_EVENTS = {"node_input", "node_output", "route", "tool_call", "run_complete"}


def _run_pipeline(request: str, q: "queue.Queue", result: dict) -> None:
    """Run the graph on a worker thread, pushing trace lines onto ``q``."""
    def _sink(record: dict, line: str) -> None:
        if record.get("event") in _FORWARD_EVENTS:
            q.put(line)

    try:
        logger = RunLogger(CONFIG.logs_dir, echo=False, subscribers=[_sink])
        app = build_graph(logger)
        initial: GraphState = {"request": request, "max_retries": CONFIG.max_retries}
        recursion_limit = 6 + 2 * (CONFIG.max_retries + 1)
        final_state = app.invoke(initial, config={"recursion_limit": recursion_limit})
        result["briefing"] = final_state.get("briefing", "")
        result["log_dir"] = logger.dir
    except Exception as exc:  # noqa: BLE001 - report failures to the client
        result["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        q.put(None)  # sentinel: run finished


@mcp.tool()
async def competitive_research(request: str, ctx: Context) -> str:
    """Produce a sourced competitive-research financial briefing.

    Runs a multi-agent pipeline: a planner decomposes the request, a researcher
    gathers sourced facts with live web search, the planner validates and may
    request another pass, and a synthesizer writes the final Markdown briefing.
    A full run performs real web searches and several Claude calls and can take
    a few minutes.

    Args:
        request: What to analyze, e.g. "Analyze Ramp's position in the
            corporate spend-management market".

    Returns:
        The briefing as Markdown.
    """
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return (
            "ANTHROPIC_API_KEY is not set for the MCP server. Add it to the `env` "
            "block of this server's entry in claude_desktop_config.json."
        )

    q: "queue.Queue" = queue.Queue()
    result: dict = {}
    worker = threading.Thread(target=_run_pipeline, args=(request, q, result), daemon=True)
    worker.start()

    await ctx.info(f"Starting research: {request}")
    # Drain trace lines to the client while the worker runs. The queue is
    # thread-safe; poll it from the async context with small sleeps.
    while True:
        try:
            line = q.get_nowait()
        except queue.Empty:
            await anyio.sleep(0.1)
            continue
        if line is None:
            break
        await ctx.info(line)

    if "error" in result:
        return f"Research failed: {result['error']}"
    briefing = result.get("briefing", "").strip()
    return briefing or "(no briefing was produced)"


if __name__ == "__main__":
    mcp.run()  # stdio transport
