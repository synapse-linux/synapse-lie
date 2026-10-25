# SPDX-License-Identifier: MIT
"""Owned post-effect crash, manual resolution, HTTP continuation and tmux IPC."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pty
import select
import signal
import socket
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time

binary, seed_binary = (str(Path(arg).resolve()) for arg in sys.argv[1:3])
tmux = str(Path(sys.argv[3]).resolve()) if len(sys.argv) > 3 else None
environment = dict(os.environ, TERM="xterm-256color", LIE_API_KEY="reconcile-fixture-key",
                   GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_NOSYSTEM="1")
for key in ("TMUX", "TMUX_PANE", "LIE_AGENT_BACKEND", "LIE_AGENT_MODEL_PATH", "LIE_AGENT_ENDPOINT", "LIE_AGENT_MODEL"):
    environment.pop(key, None)
if tmux:
    environment["LIE_AGENT_TMUX"] = tmux
requests, failures = [], []
gate, requested = threading.Event(), threading.Event()
gate.set()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        try:
            value = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.headers.get("Authorization") == "Bearer reconcile-fixture-key"
            tools = [m for m in value["messages"] if m["role"] == "tool"]
            assert len(tools) == 1 and tools[0]["tool_call_id"] == "fixture_call_0", value
            result = json.loads(tools[0]["content"])
            assert result["source"] == "operator_reconciliation" and result["execution_replayed"] is False
            assert result["decision"] == "observed" and result["result"]["exit_code"] == 0
            requests.append(value)
            requested.set()
            assert gate.wait(10)
            if value["messages"][-1]["role"] == "user":
                delta = {"tool_calls": [{"index": 0, "id": "new_scope_call", "type": "function", "function": {
                    "name": "run_command", "arguments": json.dumps({"argv": ["/bin/sh", "-c", "printf 'new scope\\n' >> counter.txt"], "timeout_ms": 1000})}}]}
                finish = "tool_calls"
            else:
                delta, finish = {"content": "Reconciled without replay."}, "stop"
            frames = [{"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                      {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}]
            data = b"".join(b"data: "+json.dumps(frame).encode()+b"\n\n" for frame in frames)+b"data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except Exception as exc:
            failures.append(repr(exc))
            self.close_connection = True


def eventually(function, timeout=8):
    deadline = time.monotonic()+timeout
    last = None
    while time.monotonic() < deadline:
        last = function()
        if last:
            return last
        time.sleep(0.03)
    raise AssertionError(f"Condition did not complete: {last!r}")


server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
thread = threading.Thread(target=server.serve_forever)
thread.start()
endpoint = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
with tempfile.TemporaryDirectory(prefix="lie-agent-reconcile-cli-") as directory:
    root = Path(directory)
    project = root / "project with 'quotes'"
    project.mkdir()
    state = root / "state"
    clients = []
    tag = hashlib.sha256(str(state).encode()).hexdigest()[:16]
    tmux_socket = Path(f"/tmp/lie-agent-{os.getuid()}/{tag}-tmux.sock")

    def run(*args, expected=0, cwd=project):
        result = subprocess.run([binary, *args, "--state-dir", str(state)], cwd=cwd, env=environment,
                                capture_output=True, text=True, timeout=12)
        assert result.returncode == expected, (args, result.returncode, result.stdout, result.stderr)
        assert "AddressSanitizer" not in result.stderr and "runtime error:" not in result.stderr, result.stderr
        return result

    def seed(approved=False):
        result = subprocess.run([seed_binary, "--seed", str(state), str(project), endpoint], cwd=project,
                                env=dict(environment, **({"LIE_AGENT_RECONCILE_SEED_APPROVED": "1"} if approved else {})),
                                capture_output=True, text=True, timeout=10)
        assert result.returncode == 0, (result.stdout, result.stderr)
        return json.loads(result.stdout)

    def status(identifier):
        return next(row for line in run("sessions", "--jsonl").stdout.splitlines()
                    if (row := json.loads(line))["id"] == identifier)

    def effects(identifier, operation=None):
        return json.loads(run("effects", identifier[:8], *( ["--operation", operation] if operation else []), "--jsonl").stdout)["effects"]

    def write_report(item):
        report = dict(schema=1, session=item["session"], operation=item["operation"], decision="observed",
                      note="Read counter.txt: the controlled command completed exactly once.", result={"exit_code": 0})
        path = root / (item["operation"]+" report.json")
        path.write_text(json.dumps(report))
        return path, report

    def database(identifier, sql):
        with sqlite3.connect(state / "sessions" / identifier / "journal.sqlite") as db:
            return db.execute(sql).fetchall()

    def rpc(identifier, nonce, report):
        path = Path(f"/tmp/lie-agent-{os.getuid()}/{tag}-{identifier}.sock")
        with socket.socket(socket.AF_UNIX) as connection:
            connection.settimeout(3)
            connection.connect(str(path))
            connection.sendall((json.dumps(dict(schema=1, op="reconcile", session=identifier, nonce=nonce, report=report))+"\n").encode())
            data = b""
            while b"\n" not in data:
                chunk = connection.recv(4096)
                assert chunk, "Control connection closed without a receipt"
                data += chunk
                assert len(data) <= 4096
            return json.loads(data)

    def terminal(identifier):
        pid, fd = pty.fork()
        if not pid:
            os.chdir(project)
            os.execve(binary, [binary, "attach", identifier, "--state-dir", str(state)], environment)
        os.set_blocking(fd, False)
        clients.append([pid, fd])
        client = clients[-1]
        eventually(lambda: status(identifier)["clients"] == 1)
        eventually(lambda: subprocess.check_output([tmux, "-S", str(tmux_socket), "list-clients", "-F", "#{client_readonly}"],
                                                   env=environment, text=True, timeout=3).strip() == "0")
        return client

    def close_terminal(client):
        os.close(client[1])
        eventually(lambda: os.waitpid(client[0], os.WNOHANG)[0] == client[0])
        clients.remove(client)

    try:
        item = seed()
        identifier, operation = item["session"], item["operation"]
        assert (project / "counter.txt").read_text() == "executed\n"
        assert effects(identifier)[0]["state"] == "dispatched"
        assert status(identifier)["needs_reconciliation"]
        path, report = write_report(item)
        other = root / "other-workspace"
        other.mkdir()
        run("reconcile", identifier, "--report", str(path), expected=1, cwd=other)
        wrong = dict(report, session="0"*32)
        path.write_text(json.dumps(wrong))
        run("reconcile", identifier, "--report", str(path), expected=1)
        assert effects(identifier)[0]["state"] == "dispatched"
        path.write_text(json.dumps(report))
        with (state / "sessions" / identifier / "owner.lock").open("rb") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            blocked = run("reconcile", identifier, "--report", str(path), expected=1)
            assert "ownership is unverified" in blocked.stderr
            assert effects(identifier)[0]["state"] == "dispatched"
        if not tmux:
            receipt = json.loads(run("reconcile", identifier[:8], "--report", str(path), "--jsonl").stdout)
            assert receipt["operation"] == operation and receipt["state"] == "completed" and not receipt["execution_replayed"]
            assert not effects(identifier) and not status(identifier)["needs_reconciliation"] and not requests
            settled = effects(identifier, operation)[0]
            assert settled["result"]["source"] == "operator_reconciliation"
            run("reconcile", identifier, "--report", str(path), expected=1)
            run("run", "--endpoint", endpoint, "--model", "fixture", "--session", identifier, "--jsonl")
            assert len(requests) == 1 and not failures, failures
        else:
            run("resume", identifier, "--detach")
            waiting = status(identifier)
            assert waiting["live_verified"] and waiting["needs_reconciliation"] and waiting["state"] == "waiting_input"
            assert rpc(identifier, "0"*32, report)["error"] == "stale_incarnation"
            assert effects(identifier)[0]["state"] == "outcome_unknown"
            receipt = json.loads(run("reconcile", identifier, "--report", str(path), "--jsonl").stdout)
            assert receipt["operation"] == operation and not requests
            idle = status(identifier)
            assert idle["state"] == "idle" and not idle["needs_reconciliation"] and idle["nonce"] == waiting["nonce"]
            assert rpc(identifier, waiting["nonce"], report)["error"] == "reconciliation_refused"
            client = terminal(identifier)
            gate.clear()
            os.write(client[1], b"/continue\n")
            assert requested.wait(5)
            assert rpc(identifier, waiting["nonce"], report)["error"] == "busy"
            gate.set()
            eventually(lambda: status(identifier)["state"] == "idle")
            close_terminal(client)
            run("stop", identifier)
            assert len(requests) == 1 and not failures, failures

            # The terminal command consumes a path as data, including spaces,
            # and also requires an explicit /continue after resolution.
            second = seed(approved=True)
            identifier, operation = second["session"], second["operation"]
            path, report = write_report(second)
            run("resume", identifier, "--detach")
            def original_scope_waiting():
                config = json.loads(database(identifier, "SELECT value FROM metadata WHERE key='config'")[0][0])
                return not config["autostart"] and status(identifier)["needs_reconciliation"]
            eventually(original_scope_waiting)
            client = terminal(identifier)
            os.write(client[1], ("/reconcile "+str(path)+"\n").encode())
            eventually(lambda: not status(identifier)["needs_reconciliation"])
            assert not effects(identifier) and len(requests) == 1
            os.write(client[1], ("/effects "+operation+"\n").encode())
            output = bytearray()
            def inspected():
                while select.select([client[1]], [], [], 0)[0]:
                    try:
                        data = os.read(client[1], 65536)
                        if not data:
                            break
                        output.extend(data)
                    except (BlockingIOError, OSError):
                        break
                return b"operator_reconciliation" in output
            eventually(inspected)
            # The prior invocation had command approval when it became
            # uncertain. Resolving it must not give a new prompt that grant.
            os.write(client[1], b"Start a different request after reconciliation\n")
            eventually(lambda: status(identifier)["state"] == "waiting_approval")
            pending = effects(identifier)
            assert len(pending) == 1 and pending[0]["state"] == "prepared"
            assert len(requests) == 2 and not failures, failures
            close_terminal(client)
            run("stop", identifier)
        assert (project / "counter.txt").read_text() == ("executed\n" * (2 if tmux else 1))
        assert len(database(identifier, "SELECT seq FROM events WHERE kind='effect.reconciled'")) == 1
        assert len(database(identifier, "SELECT operation FROM effects WHERE state='completed'")) == 1
        for file in state.rglob("*"):
            if file.is_file():
                assert b"reconcile-fixture-key" not in file.read_bytes(), file
    finally:
        gate.set()
        for pid, fd in clients:
            os.close(fd)
            try:
                os.kill(pid, signal.SIGTERM)
                os.waitpid(pid, 0)
            except ProcessLookupError:
                pass
        if tmux and tmux_socket.exists():
            subprocess.run([tmux, "-S", str(tmux_socket), "kill-server"], env=environment, capture_output=True, timeout=5)
        server.shutdown()
        server.server_close()
        thread.join()

print("Operator reconciliation CLI passed: owned crash, no replay, correlated continuation, identity/lock guards and atomic audit (CPU).")
