"""Local browser UI for the multi-agent research system.

Run this, open http://localhost:8000, type a research request, and watch the
plan -> research -> validate -> synthesize agents work live, then read the
final briefing.

It reuses the exact pipeline the CLI runs (``build_graph`` + ``GraphState``);
the only addition is a ``RunLogger`` subscriber that streams every trace event
to the browser over Server-Sent Events (SSE). No third-party dependencies — it
runs in the same virtualenv as ``main.py``.

    python server.py            # serves on http://localhost:8000
    PORT=9000 python server.py  # custom port
"""
from __future__ import annotations

import json
import os
import queue
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

from config import CONFIG
from graph import build_graph
from logging_util import RunLogger
from state import GraphState

HOST = os.environ.get("HOST", "127.0.0.1")
PORT = int(os.environ.get("PORT", "8000"))

# Sentinel pushed onto the per-run queue when the graph thread finishes.
_DONE = object()


def _run_pipeline(request: str, q: "queue.Queue") -> None:
    """Run the graph on a background thread, streaming events onto ``q``.

    The RunLogger subscriber pushes one ("event", record, line) tuple per log
    event. When the run ends we push ("done", briefing) or ("error", message),
    followed by the _DONE sentinel so the SSE generator can stop.
    """
    def _sink(record: dict, line: str) -> None:
        q.put(("event", record, line))

    try:
        logger = RunLogger(CONFIG.logs_dir, subscribers=[_sink])
        app = build_graph(logger)
        initial: GraphState = {"request": request, "max_retries": CONFIG.max_retries}
        recursion_limit = 6 + 2 * (CONFIG.max_retries + 1)
        final_state = app.invoke(initial, config={"recursion_limit": recursion_limit})
        q.put(("done", {
            "briefing": final_state.get("briefing", ""),
            "log_dir": logger.dir,
        }))
    except Exception as exc:  # noqa: BLE001 - surface any failure to the browser
        q.put(("error", {"message": f"{type(exc).__name__}: {exc}"}))
    finally:
        q.put(_DONE)


class Handler(BaseHTTPRequestHandler):
    # Quieter logging; we have our own trace.
    def log_message(self, fmt, *args):  # noqa: A003 - matches base signature
        return

    def do_GET(self) -> None:  # noqa: N802 - http.server API
        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_html()
        elif parsed.path == "/health":
            self._send_text("ok")
        elif parsed.path == "/stream":
            params = parse_qs(parsed.query)
            request = (params.get("request", [""])[0] or "").strip()
            self._stream_run(request)
        else:
            self._send_text("not found", status=404)

    # -- responses ----------------------------------------------------------

    def _send_text(self, body: str, status: int = 200) -> None:
        data = body.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "text/plain; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_html(self) -> None:
        data = INDEX_HTML.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _sse(self, payload: dict) -> None:
        self.wfile.write(f"data: {json.dumps(payload)}\n\n".encode("utf-8"))
        self.wfile.flush()

    def _stream_run(self, request: str) -> None:
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Connection", "keep-alive")
        self.send_header("X-Accel-Buffering", "no")
        self.end_headers()

        if not request:
            self._sse({"kind": "error", "message": "No request provided."})
            return

        q: "queue.Queue" = queue.Queue()
        worker = threading.Thread(target=_run_pipeline, args=(request, q), daemon=True)
        worker.start()

        try:
            while True:
                item = q.get()
                if item is _DONE:
                    break
                kind = item[0]
                if kind == "event":
                    _, record, line = item
                    self._sse({"kind": "event", "record": record, "line": line})
                elif kind == "done":
                    self._sse({"kind": "done", **item[1]})
                elif kind == "error":
                    self._sse({"kind": "error", **item[1]})
        except (BrokenPipeError, ConnectionResetError):
            # Browser navigated away / closed the tab — stop quietly.
            return


INDEX_HTML = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>Multi-Agent Research</title>
<style>
  :root { color-scheme: dark; }
  * { box-sizing: border-box; }
  body {
    margin: 0; font: 14px/1.5 -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    background: #0f1117; color: #e6e8ee;
  }
  header { padding: 18px 24px; border-bottom: 1px solid #232634; }
  header h1 { margin: 0; font-size: 17px; font-weight: 650; }
  header p { margin: 4px 0 0; color: #8b90a3; font-size: 12.5px; }
  .wrap { padding: 20px 24px; max-width: 1100px; margin: 0 auto; }
  form { display: flex; gap: 10px; margin-bottom: 18px; }
  input[type=text] {
    flex: 1; padding: 11px 13px; border-radius: 9px; border: 1px solid #2c3040;
    background: #161922; color: #e6e8ee; font-size: 14px;
  }
  input[type=text]:focus { outline: none; border-color: #4c6ef5; }
  button {
    padding: 11px 20px; border: 0; border-radius: 9px; background: #4c6ef5; color: #fff;
    font-weight: 600; cursor: pointer; font-size: 14px;
  }
  button:disabled { opacity: .5; cursor: default; }
  .pipeline { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 20px; }
  .node {
    padding: 10px 16px; border-radius: 10px; border: 1px solid #2c3040; background: #161922;
    font-weight: 600; transition: all .25s; min-width: 104px; text-align: center;
  }
  .node small { display: block; font-weight: 400; color: #8b90a3; font-size: 11px; margin-top: 2px; }
  .node.active { border-color: #4c6ef5; background: #1d2438; box-shadow: 0 0 0 2px rgba(76,110,245,.25); }
  .node.done { border-color: #2f9e6f; }
  .arrow { color: #555b70; font-size: 18px; }
  .arrow.retry { color: #c0883a; }
  .grid { display: grid; grid-template-columns: 1fr 1fr; gap: 16px; }
  @media (max-width: 860px) { .grid { grid-template-columns: 1fr; } }
  .panel { border: 1px solid #232634; border-radius: 11px; overflow: hidden; background: #12141c; }
  .panel h2 { margin: 0; padding: 11px 15px; font-size: 12.5px; text-transform: uppercase;
    letter-spacing: .04em; color: #9aa0b4; border-bottom: 1px solid #232634; }
  .panel .body { padding: 13px 15px; max-height: 60vh; overflow: auto; }
  #trace { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
    white-space: pre-wrap; word-break: break-word; color: #c7ccda; margin: 0; }
  #trace .ln { padding: 1px 0; }
  #trace .ln.route { color: #c0883a; }
  #trace .ln.tool { color: #6ab0f3; }
  #trace .ln.resp { color: #7fd1a8; }
  #briefing { white-space: pre-wrap; word-break: break-word; font-size: 13.5px; color: #e6e8ee; margin: 0; }
  .status { color: #8b90a3; font-size: 12.5px; margin-bottom: 14px; min-height: 18px; }
  .status.err { color: #f0736a; }
</style>
</head>
<body>
<header>
  <h1>Competitive-Research Multi-Agent System</h1>
  <p>plan &rarr; research &rarr; validate &rarr; synthesize &nbsp;·&nbsp; powered by Claude on LangGraph</p>
</header>
<div class="wrap">
  <form id="form">
    <input id="request" type="text" autocomplete="off"
      placeholder="e.g. Analyze Ramp's position in the corporate spend-management market" />
    <button id="run" type="submit">Run</button>
  </form>

  <div class="pipeline" id="pipeline">
    <div class="node" data-agent="planner">Plan<small>decompose</small></div>
    <span class="arrow">&rarr;</span>
    <div class="node" data-agent="researcher">Research<small>web search</small></div>
    <span class="arrow">&rarr;</span>
    <div class="node" data-agent="validate">Validate<small>quality gate</small></div>
    <span class="arrow retry" title="retry on failed validation">&#8635;</span>
    <div class="node" data-agent="synthesizer">Synthesize<small>briefing</small></div>
  </div>

  <div class="status" id="status"></div>

  <div class="grid">
    <div class="panel">
      <h2>Live trace</h2>
      <div class="body"><pre id="trace"></pre></div>
    </div>
    <div class="panel">
      <h2>Briefing</h2>
      <div class="body"><pre id="briefing"></pre></div>
    </div>
  </div>
</div>

<script>
  const form = document.getElementById("form");
  const input = document.getElementById("request");
  const runBtn = document.getElementById("run");
  const trace = document.getElementById("trace");
  const briefing = document.getElementById("briefing");
  const status = document.getElementById("status");
  const nodes = {};
  document.querySelectorAll(".node").forEach(n => nodes[n.dataset.agent] = n);

  // The "validate" graph node logs under agent "planner" (phase: validate) and
  // "graph" (route). Map agents/phases to the visual node we light up.
  function nodeForRecord(rec) {
    const a = rec.agent, phase = (rec.payload || {}).phase;
    if (a === "planner") return phase === "validate" ? nodes.validate : nodes.planner;
    if (a === "graph") return nodes.validate;
    return nodes[a] || null;
  }

  function activate(node) {
    if (!node) return;
    Object.values(nodes).forEach(n => n.classList.remove("active"));
    node.classList.add("active");
  }

  function classify(rec) {
    const e = rec.event;
    if (e === "route") return "route";
    if (e === "tool_call" || e === "tool_result") return "tool";
    if (e === "llm_response") return "resp";
    return "";
  }

  let es = null;

  form.addEventListener("submit", (ev) => {
    ev.preventDefault();
    const q = input.value.trim();
    if (!q) return;
    if (es) es.close();

    trace.textContent = "";
    briefing.textContent = "";
    status.textContent = "Running… the agents are working (real web searches + Claude calls; this can take a few minutes).";
    status.classList.remove("err");
    runBtn.disabled = true;
    Object.values(nodes).forEach(n => n.classList.remove("active", "done"));

    es = new EventSource("/stream?request=" + encodeURIComponent(q));

    es.onmessage = (m) => {
      const msg = JSON.parse(m.data);
      if (msg.kind === "event") {
        const rec = msg.record;
        const node = nodeForRecord(rec);
        if (rec.event === "node_input") activate(node);
        if (rec.event === "node_output" && node) node.classList.add("done");
        const div = document.createElement("div");
        div.className = "ln " + classify(rec);
        div.textContent = msg.line;
        trace.appendChild(div);
        div.scrollIntoView({ block: "nearest" });
      } else if (msg.kind === "done") {
        briefing.textContent = msg.briefing || "(no briefing produced)";
        Object.values(nodes).forEach(n => n.classList.remove("active"));
        nodes.synthesizer.classList.add("done");
        status.textContent = "Done. Full trace saved to " + (msg.log_dir || "logs/");
        runBtn.disabled = false;
        es.close();
      } else if (msg.kind === "error") {
        status.textContent = "Error: " + msg.message;
        status.classList.add("err");
        runBtn.disabled = false;
        es.close();
      }
    };

    es.onerror = () => {
      if (runBtn.disabled) {
        status.textContent = "Connection lost.";
        status.classList.add("err");
      }
      runBtn.disabled = false;
      if (es) es.close();
    };
  });
</script>
</body>
</html>
"""


def main() -> None:
    if not os.environ.get("ANTHROPIC_API_KEY"):
        sys.exit(
            "ANTHROPIC_API_KEY is not set. Copy .env.example to .env and add your key, "
            "or export it in your shell."
        )
    server = ThreadingHTTPServer((HOST, PORT), Handler)
    url = f"http://{'localhost' if HOST in ('127.0.0.1', '0.0.0.0') else HOST}:{PORT}"
    print(f"Multi-Agent research UI running at {url}", flush=True)
    print("Press Ctrl+C to stop.", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down.", flush=True)
        server.shutdown()


if __name__ == "__main__":
    main()
