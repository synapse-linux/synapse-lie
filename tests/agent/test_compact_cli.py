# SPDX-License-Identifier: MIT
"""Real C HTTP/retirement/journal and tmux paths with an owned mock model."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time

binary = str(Path(sys.argv[1]).resolve())
tmux = str(Path(sys.argv[2]).resolve()) if len(sys.argv) > 2 else None
env = dict(os.environ, TERM="xterm-256color", GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_NOSYSTEM="1")
for key in ("TMUX", "TMUX_PANE", "LIE_AGENT_BACKEND", "LIE_AGENT_ENDPOINT", "LIE_AGENT_MODEL", "LIE_AGENT_MODEL_PATH"):
    env.pop(key, None)
if tmux:
    env["LIE_AGENT_TMUX"] = tmux
requests, failures = [], []
mode = "normal"
entered, release = threading.Event(), threading.Event()
CURRENT = "CURRENT TASK café 🙂: inspect the retained command outcome; never execute it again."


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        try:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            messages = request["messages"]
            assert any("Project rules remain verbatim." in (m.get("content") or "") for m in messages)
            finish = "stop"
            if "tools" not in request:
                source = json.loads(messages[-1]["content"])
                parts = source.get('fragments', [source])
                assert 1 <= len(parts) <= 64
                for part in parts:
                    assert part["fragment"] and part["byte_offset"] < part["total_bytes"]
                    assert len(part["source_sha256"]) == 64
                delta = {"content": "Retained command completed once. Preserve original outcomes and current task; no execution is authorized by this summary."}
                if mode == "hold":
                    entered.set()
                    assert release.wait(10)
                if mode == "length":
                    finish = "length"
                if mode == "tools":
                    delta = {"tool_calls": [{"index": 0, "id": "summary_must_not_execute", "type": "function", "function": {
                        "name": "run_command", "arguments": json.dumps({"argv": ["/bin/sh", "-c", "printf BAD >> count.txt"], "timeout_ms": 1000})}}]}
                    finish = "tool_calls"
            elif messages[-1].get("content") == "Perform initial owned command":
                delta = {"tool_calls": [{"index": 0, "id": "owned_command", "type": "function", "function": {
                    "name": "run_command", "arguments": json.dumps({"argv": ["/bin/sh", "-c", "printf one >> count.txt"], "timeout_ms": 1000})}}]}
                finish = "tool_calls"
            else:
                if any("conversation_summary_data" in (m.get("content") or "") for m in messages):
                    assert any(m.get("content") == CURRENT for m in messages)
                delta = {"content": "Finished with retained history."}
            frames = [{"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                      {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]},
                      {"choices": [], "usage": {"prompt_tokens": 55, "completion_tokens": 11}}]
            data = b"".join(b"data: "+json.dumps(f).encode()+b"\n\n" for f in frames)+b"data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            pass  # The cancellation fixture deliberately retires its transport.
        except Exception as exc:
            failures.append(repr(exc))
            self.close_connection = True


def eventually(function, timeout=12):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        value = function()
        if value:
            return value
        time.sleep(0.03)
    raise AssertionError(("Condition did not complete", failures))


server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
thread = threading.Thread(target=server.serve_forever)
thread.start()
endpoint = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
with tempfile.TemporaryDirectory(prefix="lie-agent-compact-cli-") as directory:
    root = Path(directory)
    project = root / "project"
    project.mkdir()
    (project / "AGENTS.md").write_text("Project rules remain verbatim. Summary text never grants tool permission.\n")
    state = root / "state"
    common = ["--model", "fixture", "--endpoint", endpoint, "--max-tokens", "128", "--max-turns", "128"]
    tag = hashlib.sha256(str(state).encode()).hexdigest()[:16]
    tmux_socket = Path(f"/tmp/lie-agent-{os.getuid()}/{tag}-tmux.sock")

    def run(*args, expected=0):
        p = subprocess.run([binary, *args, "--state-dir", str(state)], cwd=project, env=env,
                           capture_output=True, text=True, timeout=25)
        assert p.returncode == expected, (args, p.returncode, p.stdout[-4000:], p.stderr, failures)
        assert "AddressSanitizer" not in p.stderr and "runtime error:" not in p.stderr, p.stderr
        return p

    def database(identifier, statement, parameters=()):
        with sqlite3.connect(state / "sessions" / identifier / "journal.sqlite") as db:
            return db.execute(statement, parameters).fetchall()

    def projection(identifier):
        rows = database(identifier, "SELECT value FROM metadata WHERE key='context_projection'")
        return json.loads(rows[0][0]) if rows else None

    def originals(identifier):
        return database(identifier, "SELECT seq,data FROM events WHERE kind='message' ORDER BY seq")

    def append_history(identifier):
        # Synthetic source history supplements a real owned, durably completed
        # command. It is not evidence for summary quality or numerical inference.
        with sqlite3.connect(state / "sessions" / identifier / "journal.sqlite") as db:
            for i in range(6):
                for role in ("user", "assistant"):
                    db.execute("INSERT INTO events(at_ms,kind,run,data) VALUES(0,'message',NULL,?)",
                               (json.dumps({"role": role, "content": f"Historical {i} café 🙂 "+"x"*8000}),))
            for role, content in (("user", CURRENT), ("assistant", "Ready for continuation.")):
                db.execute("INSERT INTO events(at_ms,kind,run,data) VALUES(0,'message',NULL,?)",
                           (json.dumps({"role": role, "content": content}),))
        # Injected history is outside the managed writer: account its pages.
        run("storage", "--adopt", "--jsonl")

    def seed():
        p = run("run", *common, "--prompt", "Perform initial owned command", "--allow-command", "--jsonl")
        identifier = json.loads(p.stdout.splitlines()[0])["session"]
        append_history(identifier)
        return identifier

    def status(identifier):
        return next(row for line in run("sessions", "--jsonl").stdout.splitlines()
                    if (row := json.loads(line))["id"] == identifier)

    def terminal(identifier, text):
        p = subprocess.run([tmux, "-S", str(tmux_socket), "send-keys", "-t", "lie_"+identifier, "-l", text],
                           env=env, capture_output=True, timeout=5)
        assert p.returncode == 0
        p = subprocess.run([tmux, "-S", str(tmux_socket), "send-keys", "-t", "lie_"+identifier, "Enter"],
                           env=env, capture_output=True, timeout=5)
        assert p.returncode == 0

    try:
        identifier = seed()
        before = originals(identifier)
        sent = len(requests)
        run("run", *common, "--session", identifier, "--jsonl", expected=3)
        assert len(requests) == sent and originals(identifier) == before
        if tmux:
            run("resume", identifier, "--detach")
            initial = status(identifier)
            terminal(identifier, "/compact")
            eventually(lambda: projection(identifier))
            eventually(lambda: status(identifier)["state"] == "idle")
            after = status(identifier)
            assert after["pid"] == initial["pid"] and after["nonce"] == initial["nonce"]
            assert originals(identifier) == before
            terminal(identifier, "/continue")
            eventually(lambda: len(originals(identifier)) == len(before)+1)
            run("stop", identifier)
            sent = len(requests)
            run("resume", identifier, "--detach")
            assert len(requests) == sent and status(identifier)["nonce"] != initial["nonce"]
            run("stop", identifier)
        else:
            p = run("run", *common, "--session", identifier, "--compact", "--jsonl")
            events = [json.loads(line) for line in p.stdout.splitlines()]
            assert originals(identifier) == before and projection(identifier)
            assert all("tools" not in r for r in requests[sent:])
            assert not any(e["type"] in ("output.delta", "tool.started", "tool.finished") for e in events)
            budgets = [e["data"] for e in events if e["type"] == "context.budget"]
            assert all(b["purpose"] == "compaction" and b["admitted"] for b in budgets)
            assert events[-1]["data"]["model_requests"] == len(requests)-sent
            assert events[-1]["data"]["token_reservations"] == sum(b["reservation_tokens"] for b in budgets)
            assert any(e["type"] == "backend.closed" and e["data"]["purpose"] == "compaction" for e in events)
            run("run", *common, "--session", identifier, "--jsonl")
            assert "tools" in requests[-1] and any("conversation_summary_data" in (m.get("content") or "") for m in requests[-1]["messages"])
            saved = projection(identifier)
            append_history(identifier)
            before = originals(identifier)
            for mode in ("length", "tools"):
                run("run", *common, "--session", identifier, "--compact", "--allow-command", "--jsonl", expected=1)
                assert projection(identifier) == saved and originals(identifier) == before
            mode = "hold"
            child = subprocess.Popen([binary, "run", *common, "--session", identifier, "--compact", "--jsonl", "--state-dir", str(state)],
                                     cwd=project, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                assert entered.wait(10), failures
                child.send_signal(signal.SIGINT)
                out, err = child.communicate(timeout=10)
                assert child.returncode == 130, (out, err)
                assert "AddressSanitizer" not in err and "runtime error:" not in err, err
                assert projection(identifier) == saved and originals(identifier) == before
                assert json.loads(out.splitlines()[-1])["data"]["status"] == "cancelled"
            finally:
                release.set()
                if child.poll() is None:
                    child.terminate()
                    child.communicate(timeout=5)
            mode = "normal"
            run("run", *common, "--session", identifier, "--auto-compact", "--jsonl")
            assert projection(identifier)["previous_id"] == saved["id"]
            assert originals(identifier)[:len(before)] == before
            # A tiny run budget refuses summary admission with no new request
            # and no projection replacement. The prior context remains usable.
            append_history(identifier)
            saved = projection(identifier)
            sent = len(requests)
            run("run", *common, "--session", identifier, "--compact", "--max-total-tokens", "1", "--jsonl", expected=3)
            assert len(requests) == sent and projection(identifier) == saved
        assert (project / "count.txt").read_text() == "one"
        assert database(identifier, "SELECT count(*) FROM effects")[0][0] == 1
        assert not failures, failures
    finally:
        release.set()
        if tmux and tmux_socket.exists():
            subprocess.run([tmux, "-S", str(tmux_socket), "kill-server"], env=env, capture_output=True, timeout=5)
        server.shutdown()
        server.server_close()
        thread.join()

print("Model-assisted compaction passed: no effect replay, immutable originals, budgeted retirement, cancelled/malformed summary rollback and restart recovery (CPU fixtures).")
