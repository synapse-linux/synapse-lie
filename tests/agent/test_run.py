# SPDX-License-Identifier: MIT
"""Full agent control-loop oracle against an owned synthetic HTTP endpoint."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import threading

SOURCE = "int answer(void) { return 41; }\n"
PATCHED = SOURCE.replace("41", "42")
requests = []
failures = []


def call(identifier, name, arguments):
    return {"index": 0, "id": identifier, "type": "function", "function": {
        "name": name, "arguments": json.dumps(arguments)}}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        try:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            replies = [m for m in request["messages"] if m["role"] == "tool"]
            if not replies:
                delta = {"tool_calls": [call("read", "read_file", {"path": "source.c"})]}
                finish = "tool_calls"
            elif len(replies) == 1:
                result = json.loads(replies[0]["content"])
                assert result["content"] == SOURCE
                assert result["sha256"] == hashlib.sha256(SOURCE.encode()).hexdigest()
                delta = {"tool_calls": [call("patch", "apply_patch", {"path": "source.c",
                    "expected_sha256": result["sha256"], "old_text": "return 41", "new_text": "return 42"})]}
                finish = "tool_calls"
            elif len(replies) == 2:
                assert "error" not in json.loads(replies[-1]["content"])
                delta = {"tool_calls": [call("check", "run_command", {"argv": [
                    "/bin/sh", "-c", "grep -q 'return 42' source.c && printf checked"], "timeout_ms": 1000})]}
                finish = "tool_calls"
            else:
                result = json.loads(replies[-1]["content"])
                assert result["exit_code"] == 0 and result["output"] == "checked"
                delta = {"content": "Updated and checked."}
                finish = "stop"
            frames = [{"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                      {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}]
            data = b"".join(b"data: " + json.dumps(f).encode() + b"\n\n" for f in frames) + b"data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except Exception as exc:
            failures.append(repr(exc))
            self.close_connection = True


server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
thread = threading.Thread(target=server.serve_forever)
thread.start()
try:
    with tempfile.TemporaryDirectory(prefix="lie-agent-run-") as directory:
        root = Path(directory)
        project = root / "project"
        project.mkdir()
        (project / "source.c").write_text(SOURCE)
        state = root / "state"
        common = [sys.argv[1], "run", "--endpoint", f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                  "--model", "fixture-only", "--workspace", str(project), "--state-dir", str(state), "--jsonl"]
        result = subprocess.run([*common, "--prompt", "Fix the answer"], capture_output=True, text=True, timeout=15)
        assert result.returncode == 3, (result.returncode, result.stdout, result.stderr)
        assert (project / "source.c").read_text() == SOURCE
        events = [json.loads(line) for line in result.stdout.splitlines()]
        assert any(e["type"] == "tool.needs_approval" for e in events)
        session = events[0]["session"]
        before = len(requests)
        result = subprocess.run([*common, "--session", session, "--allow-write", "--allow-command"], capture_output=True, text=True, timeout=15)
        assert result.returncode == 0, (result.returncode, result.stdout, result.stderr)
        events += [json.loads(line) for line in result.stdout.splitlines()]
        assert (project / "source.c").read_text() == PATCHED
        assert any(e["type"] == "run.finished" and e["data"]["status"] == "completed" for e in events)
        assert requests[before]["messages"][-1]["role"] == "tool", "Prepared patch was not completed before the next model request"
        with sqlite3.connect(state / "sessions" / session / "journal.sqlite") as db:
            assert db.execute("SELECT COUNT(*) FROM effects WHERE state='completed'").fetchone()[0] == 3
            assert db.execute("SELECT COUNT(*) FROM effects WHERE state!='completed'").fetchone()[0] == 0
            messages = [json.loads(row[0]) for row in db.execute("SELECT data FROM events WHERE kind='message' ORDER BY seq")]
            assert [m["role"] for m in messages] == ["user", "assistant", "tool", "assistant", "tool", "assistant", "tool", "assistant"]
        with sqlite3.connect(state / "index.sqlite") as db:
            assert db.execute("SELECT COUNT(*) FROM effect_latches").fetchone()[0] == 0
        assert len({e["sequence"] for e in events}) == len(events)
        assert not failures, failures
finally:
    server.shutdown()
    server.server_close()
    thread.join()
print("Agent HTTP fixture: read, denied patch, explicit resume, patch, command and final answer passed.")
