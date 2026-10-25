# SPDX-License-Identifier: MIT
"""Product storage admission, real owned command, legacy adoption and tmux wait."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time

binary = str(Path(sys.argv[1]).resolve())
tmux = str(Path(sys.argv[2]).resolve()) if len(sys.argv) > 2 else None
env = dict(os.environ, TERM="xterm-256color", GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_NOSYSTEM="1")
if tmux:
    env["LIE_AGENT_TMUX"] = tmux
requests, failures = [], []
mode = "plain"


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        try:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            results = [message for message in request["messages"] if message["role"] == "tool"]
            if mode == "command" and not results:
                # A real operator action consumes the remaining output budget
                # while generation is in flight, before any tool admission.
                current = view("storage")
                view("storage", "--quota-bytes", str(current["charged_bytes"]+4*1048576))
                delta = {"tool_calls": [{"index": 0, "id": "once", "type": "function", "function": {
                    "name": "run_command", "arguments": json.dumps({"argv": ["/bin/sh", "-c", "echo once >> changes.txt"], "timeout_ms": 2000})}}]}
                finish = "tool_calls"
            else:
                if results:
                    assert json.loads(results[-1]["content"])["exit_code"] == 0
                delta, finish = {"content": "Storage fixture complete."}, "stop"
            frames = [{"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                      {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}]
            body = b"".join(b"data: "+json.dumps(frame).encode()+b"\n\n" for frame in frames)+b"data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except Exception as error:
            failures.append(repr(error))
            self.close_connection = True


def eventually(function, timeout=10):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        result = function()
        if result:
            return result
        time.sleep(0.03)
    raise AssertionError(("Condition did not complete", failures))


server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
thread = threading.Thread(target=server.serve_forever)
thread.start()
try:
    with tempfile.TemporaryDirectory(prefix="lie-agent-storage-cli-") as temporary:
        root = Path(temporary)
        project, peer, state = root / "project", root / "peer", root / "state"
        project.mkdir()
        peer.mkdir()
        tag = hashlib.sha256(str(state).encode()).hexdigest()[:16]
        private_socket = Path(f"/tmp/lie-agent-{os.getuid()}/{tag}-tmux.sock")
        common = ["--endpoint", f"http://127.0.0.1:{server.server_port}/v1/chat/completions", "--model", "fixture", "--max-tokens", "64"]

        def run(*args, expected=0, cwd=project):
            result = subprocess.run([binary, *args, "--state-dir", str(state)], env=env, cwd=cwd,
                                    capture_output=True, text=True, timeout=18)
            assert result.returncode == expected, (args, result.returncode, result.stdout[-5000:], result.stderr, failures)
            assert "AddressSanitizer" not in result.stderr and "runtime error:" not in result.stderr, result.stderr
            return result

        def view(*args, **kwargs):
            return json.loads(run(*args, "--jsonl", **kwargs).stdout)

        def events(*args, expected=0):
            return [json.loads(line) for line in run("run", *common, *args, "--jsonl", expected=expected).stdout.splitlines()]

        def database(identifier, text):
            with sqlite3.connect(state / "sessions" / identifier / "journal.sqlite") as db:
                return db.execute(text).fetchall()

        def status(identifier):
            return next(row for line in run("sessions", "--jsonl").stdout.splitlines()
                        if (row := json.loads(line))["id"] == identifier)

        def tmux_command(*args):
            result = subprocess.run([tmux, "-S", str(private_socket), *args], env=env,
                                    capture_output=True, text=True, timeout=6)
            assert result.returncode == 0, (args, result.returncode, result.stdout, result.stderr)
            return result.stdout

        def blocked_continuations(identifier, count=256):
            sequence = database(identifier, "SELECT max(seq) FROM events")[0][0]
            journal = state / "sessions" / identifier / "journal.sqlite"
            original = hashlib.sha256(journal.read_bytes()).hexdigest()
            charged = view("storage")["charged_bytes"]
            prefix = "Storage is still unavailable:"
            before = tmux_command("capture-pane", "-p", "-S", "-10000", "-t", "lie_"+identifier).count(prefix)
            tmux_command("send-keys", "-t", "lie_"+identifier, "-l", "/continue\n"*count)

            def acknowledged_or_mutated():
                if database(identifier, "SELECT max(seq) FROM events")[0][0] != sequence:
                    return True
                return tmux_command("capture-pane", "-p", "-S", "-10000", "-t", "lie_"+identifier).count(prefix) == before+count

            eventually(acknowledged_or_mutated)
            assert database(identifier, "SELECT max(seq) FROM events")[0][0] == sequence, "A rejected continuation consumed durable recovery space"
            assert hashlib.sha256(journal.read_bytes()).hexdigest() == original
            assert view("storage")["charged_bytes"] == charged
            assert status(identifier)["live_verified"] and status(identifier)["state"] == "waiting_storage"

        try:
            initial = view("storage")
            assert initial["schema"] == 1 and initial["limit_bytes"] == 1073741824 and initial["coverage_complete"]
            assert initial["allocations"] == [] and not initial["os_blocks_reserved"]
            run("storage", "--quota-bytes", "-1", expected=2)
            run("storage", "--quota-bytes", "67108863", expected=2)
            run("sessions", "--adopt", expected=2)
            view("storage", "--quota-bytes", "67108864")
            blocked = events("--prompt", "Keep this intent exactly once", expected=3)
            identifier = blocked[0]["session"]
            assert blocked[-1]["data"]["status"] == "needs_storage" and not requests
            assert database(identifier, "SELECT count(*) FROM events WHERE kind='message'")[0][0] == 1
            # Scope and cleanup work while more model admission is refused.
            assert status(identifier)["state"] == "failed" and not status(identifier)["owner_present"]
            assert view("artifacts", identifier)["limits"]["workspace_journal_quota_enforced"]
            assert view("effects", identifier)["effects"] == []
            assert view("storage", cwd=peer)["limit_bytes"] == 1073741824
            view("storage", "--quota-bytes", "1073741824")
            completed = events("--session", identifier)
            assert completed[-1]["data"]["status"] == "completed" and len(requests) == 1
            assert sum(event["type"] == "storage.budget" for event in completed) == 1
            assert [m["content"] for m in requests[-1]["messages"] if m["role"] == "user"] == ["Keep this intent exactly once"]
            charged_before = view("storage")["charged_bytes"]
            view("remove", identifier)
            after = view("storage")
            assert after["charged_bytes"] < charged_before and not after["allocations"]

            mode = "command"
            blocked = events("--prompt", "Run an owned command once", "--allow-command", expected=3)
            identifier = blocked[0]["session"]
            assert blocked[-1]["data"]["status"] == "needs_storage" and not (project / "changes.txt").exists()
            assert database(identifier, "SELECT state FROM effects") == [("prepared",)]
            with sqlite3.connect(state / "index.sqlite") as db:
                assert db.execute("SELECT count(*) FROM effect_latches").fetchone()[0] == 0
            assert view("storage")["warning"]
            run("remove", identifier, expected=1)
            view("storage", "--quota-bytes", "1073741824")
            completed = events("--session", identifier, "--allow-command")
            assert completed[-1]["data"]["status"] == "completed" and (project / "changes.txt").read_text() == "once\n"
            assert database(identifier, "SELECT state FROM effects") == [("completed",)]

            # Old draft storage is inspected first, then explicitly adopted.
            journal = state / "sessions" / identifier / "journal.sqlite"
            digest = hashlib.sha256(journal.read_bytes()).hexdigest()
            sent = len(requests)
            with sqlite3.connect(state / "quota.sqlite") as db:
                db.execute("DELETE FROM quota_allocations WHERE session=?", (identifier,))
            unaccounted = view("storage")
            assert not unaccounted["coverage_complete"] and unaccounted["unaccounted_sessions"] == [identifier]
            run("run", *common, "--session", identifier, expected=1)
            assert len(requests) == sent and view("effects", identifier)["effects"] == []
            assert view("storage", "--adopt")["coverage_complete"]
            assert hashlib.sha256(journal.read_bytes()).hexdigest() == digest
            view("remove", identifier)
            mode = "plain"

            if tmux:
                view("storage", "--quota-bytes", "67108864")
                identifier = view("new", *common, "--detach", "--prompt", "Persistent storage wait")["id"]
                waiting = eventually(lambda: (row := status(identifier))["state"] == "waiting_storage" and row)
                assert waiting["live_verified"] and len(requests) == sent
                run("storage", "--adopt", expected=1)
                blocked_continuations(identifier)
                assert len(requests) == sent
                view("storage", "--quota-bytes", "1073741824")
                for args in (("send-keys", "-t", "lie_"+identifier, "-l", "/continue"), ("send-keys", "-t", "lie_"+identifier, "Enter")):
                    result = subprocess.run([tmux, "-S", str(private_socket), *args], env=env, capture_output=True, timeout=5)
                    assert result.returncode == 0
                eventually(lambda: len(requests) == sent+1 and status(identifier)["state"] == "idle")
                assert status(identifier)["nonce"] == waiting["nonce"] and status(identifier)["pid"] == waiting["pid"]
                run("stop", identifier)
                eventually(lambda: not status(identifier)["owner_present"])
                view("remove", identifier)
                # Repeat the same bounded wait with a prepared command whose
                # blob reservation, rather than model room, is unavailable.
                mode = "command"
                old_contents = (project / "changes.txt").read_text()
                identifier = view("new", *common, "--detach", "--allow-command", "--prompt", "Retain this owned command")["id"]
                waiting = eventually(lambda: (row := status(identifier))["state"] == "waiting_storage" and row)
                assert database(identifier, "SELECT state FROM effects") == [("prepared",)]
                sent = len(requests)
                blocked_continuations(identifier)
                assert len(requests) == sent and (project / "changes.txt").read_text() == old_contents
                view("storage", "--quota-bytes", "1073741824")
                tmux_command("send-keys", "-t", "lie_"+identifier, "-l", "/continue")
                tmux_command("send-keys", "-t", "lie_"+identifier, "Enter")
                eventually(lambda: len(requests) == sent+1 and status(identifier)["state"] == "idle")
                assert (project / "changes.txt").read_text() == old_contents+"once\n"
                assert status(identifier)["nonce"] == waiting["nonce"] and status(identifier)["pid"] == waiting["pid"]
                run("stop", identifier)
                view("remove", identifier)
            assert not failures
        finally:
            if tmux and private_socket.exists():
                subprocess.run([tmux, "-S", str(private_socket), "kill-server"], env=env, capture_output=True, timeout=5)
finally:
    server.shutdown()
    server.server_close()
    thread.join()
print("Storage CLI passed: real admission refusal/recovery, no command replay, quota release, explicit legacy adoption and tmux waiting_storage.")
