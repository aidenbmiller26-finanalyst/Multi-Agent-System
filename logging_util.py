"""Structured run logging for the multi-agent system.

Every agent's input, output, LLM request/response, and tool call is recorded
twice:

  * ``run.jsonl`` — one JSON object per event, for machine inspection.
  * ``run.log``   — a human-readable trace, for reading along as it runs.

Both are also echoed to stdout so you can watch a run live.
"""
from __future__ import annotations

import json
import os
import sys
from datetime import datetime, timezone
from typing import Any, Callable, List, Optional


def _utcnow() -> str:
    return datetime.now(timezone.utc).isoformat()


def _truncate(text: str, limit: int = 2000) -> str:
    if len(text) <= limit:
        return text
    return text[:limit] + f"\n…[truncated {len(text) - limit} chars]"


class RunLogger:
    """Writes a single run's trace to a timestamped directory."""

    def __init__(
        self,
        base_dir: str,
        run_id: Optional[str] = None,
        echo: bool = True,
        subscribers: Optional[List[Callable[[dict, str], None]]] = None,
    ):
        self.run_id = run_id or datetime.now().strftime("%Y%m%d-%H%M%S")
        self.dir = os.path.join(base_dir, self.run_id)
        os.makedirs(self.dir, exist_ok=True)
        self.jsonl_path = os.path.join(self.dir, "run.jsonl")
        self.log_path = os.path.join(self.dir, "run.log")
        self.echo = echo
        self._seq = 0
        # In-process observers. Each is called as cb(record, human_line) after
        # every event is persisted, so consumers (e.g. the web UI) can stream a
        # run live without changing file/stderr logging. See subscribe().
        self._subscribers: List[Callable[[dict, str], None]] = list(subscribers or [])
        self.log("system", "run_started", {"run_id": self.run_id, "dir": self.dir})

    def subscribe(self, callback: Callable[[dict, str], None]) -> None:
        """Register an observer invoked with (record, human_line) per event."""
        self._subscribers.append(callback)

    # -- core ---------------------------------------------------------------

    def log(self, agent: str, event: str, payload: Optional[dict] = None) -> None:
        """Record one event. ``agent`` is the node name, ``event`` its phase."""
        self._seq += 1
        record = {
            "seq": self._seq,
            "ts": _utcnow(),
            "agent": agent,
            "event": event,
            "payload": payload or {},
        }
        with open(self.jsonl_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, default=str) + "\n")

        line = self._format_human(record)
        with open(self.log_path, "a", encoding="utf-8") as fh:
            fh.write(line + "\n")
        if self.echo:
            print(line, file=sys.stderr, flush=True)

        # Fan out to live observers. A misbehaving subscriber must never break
        # the run, so swallow anything it raises.
        for cb in self._subscribers:
            try:
                cb(record, line)
            except Exception:  # noqa: BLE001 - observers are best-effort
                pass

    # -- convenience wrappers ----------------------------------------------

    def node_input(self, agent: str, data: dict) -> None:
        self.log(agent, "node_input", data)

    def node_output(self, agent: str, data: dict) -> None:
        self.log(agent, "node_output", data)

    def llm_request(self, agent: str, model: str, system: str, messages: Any, **kw) -> None:
        self.log(
            agent,
            "llm_request",
            {
                "model": model,
                "system": _truncate(system or "", 1500),
                "messages": self._summarize_messages(messages),
                **kw,
            },
        )

    def llm_response(self, agent: str, response: Any) -> None:
        """Log a Claude Message: stop reason, usage, and a block-by-block view
        that surfaces server-side tool calls (web_search / web_fetch)."""
        blocks = []
        for block in getattr(response, "content", []) or []:
            blocks.append(self._summarize_block(block))
        usage = getattr(response, "usage", None)
        self.log(
            agent,
            "llm_response",
            {
                "stop_reason": getattr(response, "stop_reason", None),
                "usage": self._usage_dict(usage),
                "blocks": blocks,
            },
        )

    def tool_call(self, agent: str, name: str, inputs: Any) -> None:
        self.log(agent, "tool_call", {"tool": name, "input": inputs})

    def tool_result(self, agent: str, name: str, result: Any) -> None:
        self.log(agent, "tool_result", {"tool": name, "result": result})

    def error(self, agent: str, message: str, **kw) -> None:
        self.log(agent, "error", {"message": message, **kw})

    # -- formatting helpers -------------------------------------------------

    @staticmethod
    def _usage_dict(usage: Any) -> dict:
        if usage is None:
            return {}
        out = {}
        for field in (
            "input_tokens",
            "output_tokens",
            "cache_read_input_tokens",
            "cache_creation_input_tokens",
        ):
            val = getattr(usage, field, None)
            if val is not None:
                out[field] = val
        return out

    @staticmethod
    def _summarize_messages(messages: Any) -> Any:
        if not isinstance(messages, list):
            return str(messages)
        summary = []
        for msg in messages:
            role = msg.get("role") if isinstance(msg, dict) else "?"
            content = msg.get("content") if isinstance(msg, dict) else msg
            if isinstance(content, str):
                summary.append({"role": role, "text": _truncate(content, 1200)})
            elif isinstance(content, list):
                types = [b.get("type", "?") if isinstance(b, dict) else type(b).__name__ for b in content]
                summary.append({"role": role, "block_types": types})
            else:
                summary.append({"role": role, "content": _truncate(str(content), 800)})
        return summary

    def _summarize_block(self, block: Any) -> dict:
        btype = getattr(block, "type", None)
        if btype == "text":
            return {"type": "text", "text": _truncate(getattr(block, "text", ""))}
        if btype == "thinking":
            return {"type": "thinking", "thinking": _truncate(getattr(block, "thinking", ""), 600)}
        if btype == "server_tool_use":
            # The model invoking a built-in tool (web_search / web_fetch).
            return {
                "type": "server_tool_use",
                "name": getattr(block, "name", None),
                "input": getattr(block, "input", None),
            }
        if btype in ("web_search_tool_result", "web_fetch_tool_result"):
            return {"type": btype, "content": self._summarize_tool_result(block)}
        return {"type": btype or type(block).__name__}

    @staticmethod
    def _summarize_tool_result(block: Any) -> Any:
        content = getattr(block, "content", None)
        # web_search returns a list of results; web_fetch returns a document.
        if isinstance(content, list):
            items = []
            for item in content:
                items.append(
                    {
                        "title": getattr(item, "title", None),
                        "url": getattr(item, "url", None),
                    }
                )
            return items
        # web_fetch result: surface the retrieved URL.
        url = getattr(content, "url", None) or getattr(block, "url", None)
        return {"url": url}

    def _format_human(self, record: dict) -> str:
        agent = record["agent"]
        event = record["event"]
        head = f"[{record['ts']}] #{record['seq']:03d} {agent:<12} {event}"
        payload = record["payload"]
        detail = ""

        if event == "llm_response":
            usage = payload.get("usage", {})
            blocks = payload.get("blocks", [])
            tool_uses = [b for b in blocks if b.get("type") == "server_tool_use"]
            tool_lines = [
                f"      ↳ tool: {b.get('name')} {json.dumps(b.get('input'), default=str)[:160]}"
                for b in tool_uses
            ]
            detail = (
                f"\n      stop={payload.get('stop_reason')} usage={usage}"
                + ("\n" + "\n".join(tool_lines) if tool_lines else "")
            )
        elif event in ("tool_call", "tool_result"):
            detail = "\n      " + _truncate(json.dumps(payload, default=str), 400)
        elif event in ("node_input", "node_output", "llm_request", "error", "run_started"):
            keys = ", ".join(payload.keys())
            detail = f"  ({keys})" if keys else ""

        return head + detail
