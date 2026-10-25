# SPDX-License-Identifier: MIT
"""C discovery -> owned HTTP tool loop -> durable profile/tmux. No real model or Avahi."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import json
import os
from pathlib import Path
import pty
import select
import signal
import sqlite3
import socket
import subprocess
import sys
import tempfile
import threading
import time

binary = str(Path(sys.argv[1]).resolve())
tmux = str(Path(sys.argv[2]).resolve()) if len(sys.argv) > 2 else None
mode = "normal"
expected_auth = None
requests = []
failures = []

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_GET(self):
        try:
            assert self.headers.get("Authorization") is None and self.headers.get("Cookie") is None
            requests.append(("GET", self.path))
            assert self.path in ("/health/ready", "/v1/models")
            status = 503 if mode == "not-ready" and self.path == "/health/ready" else 200
            data = {"status": "OUT_OF_SERVICE" if status == 503 else "UP"} if self.path == "/health/ready" else {
                "data": [{"id": "missing-model" if mode == "missing-model" else 3 if mode == "invalid-models" else "fixture-model"}]}
            if mode == "denied":
                status = 401
            if mode == "redirect":
                status = 302
            raw = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            if status == 302:
                self.send_header("Location", "/forbidden")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        except Exception as error:
            failures.append(repr(error))

    def do_POST(self):
        try:
            assert self.path == "/v1/chat/completions" and self.headers.get("Authorization") == expected_auth
            data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert data["model"] == "fixture-model" and data["stream"]
            requests.append(("POST", self.path))
            tools = [m for m in data["messages"] if m["role"] == "tool"]
            if tools:
                delta, finish = {"content": "Owned discovery fixture completed."}, "stop"
            else:
                delta = {"tool_calls": [{"index": 0, "id": "discovery_read", "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps({"path": "input.txt"})}}]}
                finish = "tool_calls"
            frames = [{"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                      {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}]
            raw = b"".join(b"data: " + json.dumps(f).encode() + b"\n\n" for f in frames) + b"data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        except Exception as error:
            failures.append(repr(error))
            self.close_connection = True

def eventually(function, timeout=8):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = function()
        if value:
            return value
        time.sleep(0.02)
    raise AssertionError("Owned discovery fixture condition timed out")

server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
thread = threading.Thread(target=server.serve_forever)
thread.start()
try:
    with tempfile.TemporaryDirectory(prefix="lie-agent-discovery-connect-") as temporary:
        root = Path(temporary)
        project = root / "project"
        project.mkdir()
        (project / "input.txt").write_text("Owned input.\n")
        state = root / "state"
        marker = root / "browse.log"
        environment = {k: v for k, v in os.environ.items() if not k.startswith(("LIE_AGENT_", "LIE_DISCOVERY_"))}
        environment.update(LIE_API_KEY="ambient-secret", SELECTED_KEY="named-secret",
                           LIE_DISCOVERY_FIXTURE_PORT=str(server.server_port), LIE_DISCOVERY_FIXTURE_MARKER=str(marker),
                           LIE_AGENT_ENDPOINT="http://127.0.0.1:1/unselected",
                           http_proxy="http://127.0.0.1:1", HTTP_PROXY="http://127.0.0.1:1",
                           ALL_PROXY="http://127.0.0.1:1", all_proxy="http://127.0.0.1:1",
                           NO_PROXY="", no_proxy="", TERM="xterm-256color")
        if tmux:
            environment["LIE_AGENT_TMUX"] = tmux

        def run(*args, expected=0, selected_state=state, extra_env=None):
            result = subprocess.run([binary, *args, "--state-dir", str(selected_state)], cwd=project,
                                    env={**environment, **(extra_env or {})}, capture_output=True, text=True, timeout=12)
            assert result.returncode == expected, (args, result.returncode, result.stdout, result.stderr)
            assert not any(s in result.stdout + result.stderr for s in
                           ("AddressSanitizer", "runtime error:", "ambient-secret", "named-secret"))
            return result

        def profile(identifier):
            path = state / "sessions" / identifier / "journal.sqlite"
            with sqlite3.connect(path) as database:
                config = json.loads(database.execute("SELECT value FROM metadata WHERE key='config'").fetchone()[0])
                selected = [json.loads(row[0]) for row in database.execute("SELECT data FROM events WHERE kind='discovery.selected'")]
            assert b"ambient-secret" not in path.read_bytes() and b"named-secret" not in path.read_bytes()
            return config, selected

        peer = json.loads(run("discover", "--jsonl", "--window-ms", "1").stdout)["peers"][0]["id"]
        assert not state.exists()
        if not tmux:
            for i, scenario in enumerate(("not-ready", "missing-model", "invalid-models", "denied", "redirect")):
                mode = scenario
                before = sum(kind == "POST" for kind, path in requests)
                target = root / f"rejected-{i}"
                run("run", "--peer", peer[:12], "--model", "fixture-model", "--prompt", "Read input",
                    selected_state=target, expected=1)
                assert not target.exists() and sum(kind == "POST" for kind, path in requests) == before
            mode = "normal"
            for scenario in ("empty", "unavailable", "wrong-major", "invalid"):
                target = root / ("sdk-" + scenario)
                run("run", "--peer", peer[:12], "--model", "fixture-model", "--prompt", "Read",
                    selected_state=target, expected=1, extra_env={"LIE_DISCOVERY_FIXTURE_MODE": scenario})
                assert not target.exists()
            for extra in (("--endpoint", "http://127.0.0.1:1/x"), ("--backend", "native"),
                          ("--session", "a" * 32), ("--model-path", "/unused")):
                before = marker.read_text()
                run("run", "--peer", peer[:12], "--model", "fixture-model", "--prompt", "Read", *extra, expected=2)
                assert marker.read_text() == before and not state.exists()

            result = run("run", "--peer", peer[:12], "--model", "fixture-model", "--prompt", "Read input", "--jsonl")
            identifier = json.loads(result.stdout.splitlines()[0])["session"]
            config, selected = profile(identifier)
            assert len(selected) == 1 and config["discovery"] == selected[0]
            assert config["api_key_env"] == "" and selected[0]["credential_mode"] == "none"
            assert selected[0]["endpoint"] == f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
            assert not selected[0]["identity_verified"] and not selected[0]["inference_qualified"]
            browses, gets = marker.read_text(), sum(kind == "GET" for kind, path in requests)
            run("run", "--session", identifier, "--prompt", "Continue", "--jsonl",
                extra_env={"LIE_DISCOVERY_FIXTURE_MODE": "unavailable"})
            assert marker.read_text() == browses and sum(kind == "GET" for kind, path in requests) == gets
            assert len(profile(identifier)[1]) == 1
            before = len(requests)
            run("run", "--session", identifier, "--prompt", "Continue", "--endpoint",
                "http://127.0.0.1:1/retarget", "--jsonl", expected=1)
            assert len(requests) == before
            path = state / "sessions" / identifier / "journal.sqlite"
            invalid = json.loads(json.dumps(config))
            invalid["discovery"]["endpoint"] = "http://name@127.0.0.1:8123/v1/chat/completions"
            with sqlite3.connect(path) as database:
                database.execute("UPDATE metadata SET value=? WHERE key='config'", (json.dumps(invalid),))
            run("run", "--session", identifier, "--prompt", "Continue", "--jsonl", expected=1)
            assert len(requests) == before
            with sqlite3.connect(path) as database:
                database.execute("UPDATE metadata SET value=? WHERE key='config'", (json.dumps(config),))
            invalid = json.loads(json.dumps(config))
            invalid["endpoint"] = "http://127.0.0.1:1/corrupted"
            with sqlite3.connect(path) as database:
                database.execute("UPDATE metadata SET value=? WHERE key='config'", (json.dumps(invalid),))
            run("run", "--session", identifier, "--prompt", "Continue", "--jsonl", expected=1)
            assert len(requests) == before
            with sqlite3.connect(path) as database:
                database.execute("UPDATE metadata SET value=? WHERE key='config'", (json.dumps(config),))

            expected_auth = "Bearer named-secret"
            result = run("run", "--peer", peer, "--model", "fixture-model", "--api-key-env", "SELECTED_KEY",
                         "--prompt", "Read", "--jsonl")
            named_id = json.loads(result.stdout.splitlines()[0])["session"]
            assert profile(named_id)[0]["api_key_env"] == "SELECTED_KEY"
            expected_auth = None
            result = run("run", "--peer", peer, "--model", "fixture-model", "--prompt", "Read", "--jsonl",
                         extra_env={"LIE_DISCOVERY_FIXTURE_MODE": "partial"})
            assert profile(json.loads(result.stdout.splitlines()[0])["session"])[0]["discovery"]["scan_partial"]
        else:
            clients = []
            tag = hashlib.sha256(str(state.resolve()).encode()).hexdigest()[:16]
            socket_path = f"/tmp/lie-agent-{os.getuid()}/{tag}-tmux.sock"
            identifier = None
            def rows():
                return [json.loads(line) for line in run("sessions", "--jsonl").stdout.splitlines()]
            def status():
                return next((row for row in rows() if row["id"] == identifier), {})
            def terminal(args):
                pid, fd = pty.fork()
                if not pid:
                    os.chdir(project)
                    os.execve(binary, [binary, *args, "--state-dir", str(state)], environment)
                os.set_blocking(fd, False)
                clients.append((pid, fd))
                return pid, fd
            try:
                identifier = json.loads(run("new", "--peer", peer[:12], "--model", "fixture-model",
                                            "--prompt", "Read input", "--detach", "--jsonl").stdout)["id"]
                first = eventually(lambda: (s := status()).get("state") == "idle" and s)
                assert first["live_verified"] and len(profile(identifier)[1]) == 1
                control = f"/tmp/lie-agent-{os.getuid()}/{tag}-{identifier}.sock"
                with socket.socket(socket.AF_UNIX) as client:
                    client.settimeout(3)
                    client.connect(control)
                    client.sendall((json.dumps({"schema": 1, "op": "credentials", "session": identifier,
                                                "nonce": first["nonce"], "api_key": "unbound-test-value"}) + "\n").encode())
                    data = b""
                    while b"\n" not in data:
                        chunk = client.recv(4096)
                        assert chunk
                        data += chunk
                    assert json.loads(data)["error"] == "discovery_credential_not_bound"
                browses, gets = marker.read_text(), sum(kind == "GET" for kind, path in requests)
                environment["LIE_DISCOVERY_FIXTURE_MODE"] = "unavailable"
                run("stop", identifier, "--jsonl")
                run("resume", identifier, "--detach", "--jsonl")
                resumed = eventually(lambda: (s := status()).get("live_verified") and s)
                assert resumed["nonce"] != first["nonce"] and resumed["pid"] != first["pid"]
                pid, fd = terminal(["attach", identifier])
                eventually(lambda: status().get("clients") == 1)
                before = sum(kind == "POST" for kind, path in requests)
                os.write(fd, b"Continue with the same server\n")
                eventually(lambda: sum(kind == "POST" for kind, path in requests) > before and status().get("state") == "idle")
                os.write(fd, b"\x02d")
                eventually(lambda: os.waitpid(pid, os.WNOHANG)[0] == pid)
                os.close(fd); clients.remove((pid, fd))
                assert marker.read_text() == browses and sum(kind == "GET" for kind, path in requests) == gets
                assert len(profile(identifier)[1]) == 1 and profile(identifier)[0]["api_key_env"] == ""
                run("stop", identifier, "--jsonl")

                def selector(extra, answer, expected):
                    pid, fd = terminal(extra)
                    output = bytearray()
                    def displayed():
                        while select.select([fd], [], [], 0)[0]:
                            try:
                                part = os.read(fd, 65536)
                            except BlockingIOError:
                                break
                            assert part
                            output.extend(part)
                        return b"Select a session number" in output
                    eventually(displayed)
                    os.write(fd, answer)
                    result = eventually(lambda: (r := os.waitpid(pid, os.WNOHANG))[0] == pid and r)
                    assert os.waitstatus_to_exitcode(result[1]) == expected, output
                    os.close(fd)
                    clients.remove((pid, fd))

                # Existing sessions keep their own saved connection; a peer flag
                # cannot retarget a row chosen in the ordinary project selector.
                selector(["--peer", peer[:12], "--model", "fixture-model"], b"1\n", 1)
                assert marker.read_text() == browses

                # Choosing New inside that same selector performs exactly one
                # fresh selection and hands a named credential through private IPC.
                environment["LIE_DISCOVERY_FIXTURE_MODE"] = "normal"
                expected_auth = "Bearer named-secret"
                previous = identifier
                selector(["--peer", peer[:12], "--model", "fixture-model",
                          "--api-key-env", "SELECTED_KEY", "--prompt", "Read",
                          "--detach"], b"n\n", 0)
                identifier = next(row["id"] for row in rows() if row["id"] != previous)
                eventually(lambda: status().get("state") == "idle")
                assert profile(identifier)[0]["api_key_env"] == "SELECTED_KEY"
                assert len(profile(identifier)[1]) == 1
                assert marker.read_text() == browses + "browse\n"
                run("stop", identifier, "--jsonl")
            finally:
                for pid, fd in clients:
                    os.close(fd)
                    try:
                        os.kill(pid, signal.SIGTERM)
                        os.waitpid(pid, 0)
                    except ProcessLookupError:
                        pass
                if identifier:
                    subprocess.run([binary, "stop", identifier, "--state-dir", str(state)], cwd=project,
                                   env=environment, capture_output=True, timeout=10)
                subprocess.run([tmux, "-S", socket_path, "kill-server"], capture_output=True, timeout=5)
        assert not failures, failures
finally:
    server.shutdown()
    thread.join(timeout=5)
    assert not thread.is_alive()
    server.server_close()
print("Explicit discovery selection, credential binding and durable endpoint continuity pass (owned CPU fixtures only).")
