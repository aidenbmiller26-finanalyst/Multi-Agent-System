# 🔎 Competitive-Research Multi-Agent System

> Turn a one-line research request into a **sourced competitive-research briefing** — produced by three Claude agents orchestrated with LangGraph, with every step logged.

<p>
  <img alt="Python" src="https://img.shields.io/badge/python-3.9%2B-blue">
  <img alt="Model" src="https://img.shields.io/badge/Claude-Opus%204.8-7c5cff">
  <img alt="Orchestration" src="https://img.shields.io/badge/LangGraph-orchestrated-1f9e6f">
  <img alt="License" src="https://img.shields.io/badge/license-MIT-green">
</p>

A **planner** decomposes your request into a checkable plan, a **researcher**
gathers sourced facts with live web search, the planner **validates** the result
and retries if it falls short, and a **synthesizer** writes the final Markdown
briefing. Run it from the CLI, watch the agents work live in a **browser**, or
call it as an **MCP tool inside the Claude desktop app**.

## Demo

<!-- Record a short clip of `python server.py` and drop it here, e.g.:
     ![demo](docs/demo.gif)  -->
*Live browser view — the four agents light up as they run, the trace streams in,
and the briefing renders when done. (Add a `docs/demo.gif` screen recording here.)*

```text
┌────────┐   ┌──────────┐   ┌──────────┐   ┌──────────────┐
│  Plan  │ → │ Research │ → │ Validate │ ↻ │  Synthesize  │ → briefing.md
└────────┘   └──────────┘   └────┬─────┘   └──────────────┘
                                 └── retry on failed validation
```

## Agents

| Agent | Role | Tools |
|-------|------|-------|
| **Planner** | Decomposes the request into a checkable plan, then **validates** the researcher's output against that plan and **retries on bad output**. | Structured outputs (`messages.parse`) |
| **Researcher** | Gathers sourced facts for every plan task. | Server-side `web_search` + `web_fetch` |
| **Synthesizer** | Writes the final Markdown briefing strictly from the dossier. | — (no web access, for traceability) |

## Orchestration (LangGraph)

```
START → plan → research → validate ──(pass | retries exhausted)──→ synthesize → END
                  ▲                          │
                  └──────────(fail)──────────┘
```

The graph makes every state transition explicit. The conditional edge after
`validate` is the planner's retry loop: failed validation routes back to `research`
with the planner's feedback attached; once it passes (or `MAS_MAX_RETRIES` is hit)
it routes to `synthesize`. Topology lives in [graph.py](graph.py); the shared state
is [state.py](state.py).

## Logging

Each run writes a timestamped directory under `logs/`:

- `run.jsonl` — one structured event per line (node I/O, every LLM request/response
  with token usage and stop reason, every `web_search`/`web_fetch` call and its
  results).
- `run.log` — the same trace, human-readable, also streamed to stderr live.
- `briefing.md` — the final briefing.

Server-side tool calls are extracted from `server_tool_use` /
`web_search_tool_result` / `web_fetch_tool_result` blocks, so you see exactly what
the researcher searched and fetched.

## Prerequisites

- **Python 3.9+** for the CLI and browser UI.
- **Python 3.10+** (3.12 recommended) *only* for the Claude Desktop MCP server — the official MCP SDK requires it, so it uses a separate venv.
- An **Anthropic API key** with web search / fetch access (`ANTHROPIC_API_KEY`).
- The CLI and browser UI have **no third-party dependencies beyond `requirements.txt`** (`anthropic`, `langgraph`, `pydantic`, `python-dotenv`).

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env   # then add your ANTHROPIC_API_KEY
```

Model defaults to `claude-opus-4-8` (adaptive thinking, `effort=high`).

## Usage

```bash
python main.py "Analyze Ramp's position in the corporate spend-management market"
# or, interactively:
python main.py
```

The briefing prints to stdout and is saved to `logs/<timestamp>/briefing.md`.

## Browser UI

Run the agents from a local web page and watch them work live:

```bash
python server.py            # serves http://localhost:8000 (uses the same .venv)
# PORT=9000 python server.py to change the port
```

Open the URL, type a research request, and click **Run**. The four agents
(`plan → research → validate → synthesize`) light up as they execute, the live
trace streams in (every LLM call, token usage, and `web_search`/`web_fetch`),
and the final briefing renders when done. Each run makes real Anthropic API
calls and is also saved under `logs/<timestamp>/`. `server.py` uses only the
Python standard library — no extra dependencies beyond `requirements.txt`.

## Claude Desktop (MCP)

Expose the pipeline to the Claude desktop app as an MCP tool,
`competitive_research`. The official MCP SDK needs Python ≥ 3.10, so it lives in
its own virtualenv, separate from the project's 3.9 `.venv`:

```bash
python3.12 -m venv .venv-mcp
.venv-mcp/bin/pip install -r requirements-mcp.txt
.venv-mcp/bin/mcp dev mcp_server.py   # optional: test in the MCP Inspector
```

Then add the server to Claude Desktop's config at
`~/Library/Application Support/Claude/claude_desktop_config.json` (macOS) — see
[claude_desktop_config.example.json](claude_desktop_config.example.json) for a
paste-in entry. Use **absolute paths** to `.venv-mcp/bin/python` and
`mcp_server.py`, and put your key in the `env` block:

```json
{
  "mcpServers": {
    "competitive-research": {
      "command": "/abs/path/Multi-Agent System/.venv-mcp/bin/python",
      "args": ["/abs/path/Multi-Agent System/mcp_server.py"],
      "env": { "ANTHROPIC_API_KEY": "sk-ant-..." }
    }
  }
}
```

Restart Claude Desktop; the `competitive_research` tool then appears. A call runs
the full pipeline (real web searches + several Claude calls — a few minutes) and
returns the briefing as Markdown, streaming progress to the app as it goes. The
tool talks JSON-RPC over stdout, so it never prints to stdout itself and writes
its trace to `logs/<timestamp>/` instead.

## Configuration

Environment variables (see [config.py](config.py)):

| Var | Default | Meaning |
|-----|---------|---------|
| `ANTHROPIC_API_KEY` | — | Required. Read by the SDK. |
| `MAS_MODEL` | `claude-opus-4-8` | Claude model. |
| `MAS_EFFORT` | `high` | Thinking/effort level (`low`…`max`). |
| `MAS_MAX_RETRIES` | `2` | Max research re-attempts before synthesizing with caveats. |
| `MAS_LOGS_DIR` | `logs` | Where run traces are written. |

## Layout

```
config.py          # configuration
llm.py             # shared Anthropic client
state.py           # graph state + Pydantic schemas (Plan, Validation, ...)
logging_util.py    # RunLogger (jsonl + human-readable trace)
agents/
  planner.py       # decompose + validate
  researcher.py    # web_search/web_fetch agentic loop
  synthesizer.py   # final briefing
graph.py           # LangGraph assembly
main.py            # CLI entry point
server.py          # local browser UI (live agent view) — stdlib only
mcp_server.py      # MCP server for Claude Desktop (needs .venv-mcp / Python 3.12)
requirements-mcp.txt
claude_desktop_config.example.json
```

## Security

Never commit a real API key — `.env` and `.env.*` are git-ignored, and only the
placeholder `.env.example` is tracked. See [SECURITY.md](SECURITY.md) for secret
handling and how to report vulnerabilities.

## License

Released under the [MIT License](LICENSE).
# MCP-SERVER
