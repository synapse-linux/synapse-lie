# SPDX-License-Identifier: MIT
"""Actual C owners, local SSE and held synthetic inference; no real model."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import hashlib
import http.client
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
from urllib.parse import urlsplit

binary = str(Path(sys.argv[1]).resolve())
variant = sys.argv[2]
tmux = str(Path(sys.argv[3]).resolve()) if variant == "tmux" else None
release = threading.Event()
calls, failures = [], []

class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass
    def do_POST(self):
        try:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.headers.get("Authorization") == "Bearer model-fixture-key"
            calls.append(request)
            assert release.wait(15), "Owned model request was not released"
            if any(message["role"] == "tool" for message in request["messages"]):
                delta, finish = {"content": "Owned observer model fixture completed."}, "stop"
            else:
                delta = {"tool_calls": [{"index": 0, "id": "observer_read", "type": "function",
                    "function": {"name": "read_file", "arguments": json.dumps({"path": "fixture.txt"})}}]}
                finish = "tool_calls"
            frames = [{"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                      {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}]
            raw = b"".join(b"data: " + json.dumps(value).encode() + b"\n\n" for value in frames) + b"data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as error:
            failures.append(repr(error))

def eventually(function, timeout=8):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        value = function()
        if value: return value
        time.sleep(0.02)
    raise AssertionError("Owned product observer condition timed out")

server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
thread = threading.Thread(target=server.serve_forever)
thread.start()
try:
    with tempfile.TemporaryDirectory(prefix="lie-agent-observer-product-") as temporary:
        root = Path(temporary)
        project, state = root / "project", root / "state"
        project.mkdir()
        (project / "fixture.txt").write_text("NATIVE-CPU-FIXTURE owned file.\n")
        gate = root / "native-release"
        environment = {k: v for k, v in os.environ.items() if not k.startswith("LIE_AGENT_")}
        environment.update(LIE_API_KEY="model-fixture-key", TERM="xterm-256color")
        if tmux: environment["LIE_AGENT_TMUX"] = tmux
        if variant == "native":
            environment["LIE_AGENT_FIXTURE_PREFILL_GATE"] = str(gate)
            environment["LIE_AGENT_FIXTURE_RETAIN_MODEL_CLOSE"] = "1"
        backend = ["--backend", "native", "--model-path", ":fixture:", "--chunk", "2", "--max-tokens", "512"] if variant == "native" else [
            "--endpoint", f"http://127.0.0.1:{server.server_port}/v1/chat/completions"]
        prompt = "AGENT-NATIVE-SCRIPT" if variant == "native" else "Read the owned file"
        process, identifier, terminal = None, None, None
        clients, header_files = [], []
        def cli(*args, expected=0):
            result = subprocess.run([binary, *args, "--workspace", str(project), "--state-dir", str(state)],
                                    cwd=project, env=environment, capture_output=True, text=True, timeout=12)
            assert result.returncode == expected, (args, result.returncode, result.stdout, result.stderr)
            assert all(value not in result.stdout + result.stderr for value in
                       ("model-fixture-key", "AddressSanitizer", "runtime error:"))
            return result
        def status():
            return next((json.loads(line) for line in cli("sessions", "--jsonl").stdout.splitlines()
                         if json.loads(line)["id"] == identifier), {})
        def observation():
            info = json.loads(cli("observer", identifier, "--jsonl").stdout)
            path = Path(info["headers_file"])
            assert path.stat().st_mode & 0o777 == 0o600
            header_files.append(path)
            auth = path.read_text().strip().split(": ", 1)[1]
            return info, auth
        def get(info, auth, path="/v1/session/snapshot", cursor=None):
            connection = http.client.HTTPConnection("127.0.0.1", urlsplit(info["events_url"]).port, timeout=3)
            headers = {"Authorization": auth}
            if cursor: headers["Last-Event-ID"] = cursor
            connection.request("GET", path, headers=headers)
            response = connection.getresponse()
            data = response.read()
            connection.close()
            return response.status, json.loads(data)
        def stream(info, auth):
            connection = http.client.HTTPConnection("127.0.0.1", urlsplit(info["events_url"]).port, timeout=5)
            connection.request("GET", "/v1/session/events", headers={"Authorization": auth})
            response = connection.getresponse()
            assert response.status == 200
            clients.append((connection, response))
            return response
        def frame(response):
            result = {}
            while True:
                line = response.readline()
                if not line: return None
                line = line.decode().rstrip("\r\n")
                if not line:
                    if "data" in result: return result
                    continue
                if line.startswith(":"): continue
                key, value = line.split(":", 1)
                result[key] = json.loads(value.lstrip()) if key == "data" else value.lstrip()
        with tempfile.TemporaryFile(mode="w+") as output, tempfile.TemporaryFile(mode="w+") as diagnostic:
            try:
                if variant == "http":
                    cli("sessions", "--observe", expected=2)
                    cli("run", *backend, "--model", "fixture", "--prompt", prompt,
                        "--observer-port", "0", expected=2)
                    cli("run", *backend, "--model", "fixture", "--prompt", prompt,
                        "--observe", "--observer-port", "65536", expected=2)
                    assert not state.exists()
                    with socket.socket() as occupied:
                        occupied.bind(("127.0.0.1", 0)); occupied.listen(1)
                        refused = cli("run", *backend, "--model", "fixture", "--prompt", prompt,
                                      "--observe", "--observer-port", str(occupied.getsockname()[1]), expected=1)
                        assert "Cannot bind local observer listener" in refused.stderr and not calls
                if variant == "tmux":
                    identifier = json.loads(cli("new", *backend, "--model", "fixture", "--observe",
                                                "--prompt", prompt, "--detach", "--jsonl").stdout)["id"]
                else:
                    process = subprocess.Popen(
                        [binary, "run", *backend, "--model", "fixture", "--observe", "--prompt", prompt,
                         "--workspace", str(project), "--state-dir", str(state), "--jsonl"],
                        cwd=project, env=environment, stdout=output, stderr=diagnostic)
                    def started():
                        output.seek(0)
                        for line in output.read().splitlines():
                            try:
                                value = json.loads(line)
                                if value.get("type") == "run.started": return value["session"]
                            except json.JSONDecodeError: pass
                        return None
                    identifier = eventually(started)
                if variant == "native":
                    eventually(lambda: Path(str(gate) + ".entered").exists())
                else:
                    eventually(lambda: len(calls) == 1)
                initial = status()
                assert initial["live_verified"] and initial["state"] == "running"
                info, auth = observation()
                assert info["epoch"] == initial["nonce"]
                code, snapshot = get(info, auth)
                assert code == 200 and snapshot["state"]["state"] == "running"
                assert snapshot["connection"]["configured_model"] == "fixture"
                assert snapshot["connection"]["configured_backend"] == ("native" if variant == "native" else "http")
                assert not snapshot["connection"]["identity_verified"]
                response = stream(info, auth)
                first = frame(response)
                assert first["event"] == "agent.snapshot"
                assert first["data"]["epoch"] == info["epoch"]
                # A disconnected observer has no cancellation or model-credit role.
                detached = stream(info, auth)
                assert frame(detached)["event"] == "agent.snapshot"
                detached.close()
                clients[-1][0].close()
                clients.pop()
                assert status()["nonce"] == initial["nonce"]
                if variant == "tmux":
                    pid, fd = pty.fork()
                    if not pid:
                        os.chdir(project)
                        os.execve(binary, [binary, "attach", identifier, "--state-dir", str(state)], environment)
                    terminal = (pid, fd)
                    eventually(lambda: status().get("clients") == 1)
                    os.close(fd)
                    eventually(lambda: os.waitpid(pid, os.WNOHANG)[0] == pid)
                    terminal = None
                    assert status()["live_verified"] and status()["nonce"] == initial["nonce"]
                release.set()
                gate.touch()
                seen = []
                while True:
                    value = frame(response)
                    if value is None: break
                    if value["event"] == "agent.event":
                        seen.append(value)
                        assert value["id"] == value["data"]["cursor"] and value["data"]["session"] == identifier
                        if value["data"]["type"] == "run.finished": break
                assert seen and all(a["data"]["sequence"] < b["data"]["sequence"] for a, b in zip(seen, seen[1:]))
                if variant == "tmux":
                    eventually(lambda: status().get("state") == "idle")
                else:
                    if variant == "native":
                        blocked = eventually(lambda: (s := status()).get("state") == "retirement_blocked" and s)
                        assert blocked["nonce"] == initial["nonce"] and process.poll() is None
                        assert get(info, auth)[1]["state"]["state"] == "retirement_blocked"
                        assert Path(info["headers_file"]).exists()
                        process.send_signal(signal.SIGINT)
                    process.wait(timeout=8)
                    assert process.returncode == (1 if variant == "native" else 0), process.returncode
                db_path = state / "sessions" / identifier / "journal.sqlite"
                with sqlite3.connect(db_path) as database:
                    durable = {seq: (kind, json.loads(data)) for seq, kind, data in database.execute("SELECT seq,kind,data FROM events")}
                    results = database.execute("SELECT state FROM effects").fetchall()
                    config = json.loads(database.execute("SELECT value FROM metadata WHERE key='config'").fetchone()[0])
                assert config["observer_enabled"] and config["observer_port"] == 0
                assert results == [("completed",)], results
                if variant == "native":
                    retirement = [data for kind, data in durable.values() if kind == "native.retirement"]
                    assert any(value["retirement_blocked"] and value["lease_held"] for value in retirement)
                    assert retirement[-1]["model_retired"] and not retirement[-1]["lease_held"]
                    assert retirement[-1]["process_exit_code"] == 1
                for value in seen:
                    actual = durable[value["data"]["sequence"]]
                    assert actual == (value["data"]["type"], value["data"]["data"])
                assert len(calls) == (0 if variant == "native" else 2)
                secret = auth.split()[-1].encode()
                assert all(secret not in p.read_bytes() for p in state.rglob("*") if p.is_file())
                if variant == "tmux":
                    # Intentional owner loss: the new owner rotates the epoch and
                    # removes the stale header file while holding the writer lease.
                    os.kill(initial["pid"], signal.SIGKILL)
                    eventually(lambda: not status().get("owner_present", True))
                    old_path = Path(info["headers_file"])
                    assert old_path.exists()
                    cli("resume", identifier, "--detach", "--jsonl")
                    fresh, fresh_auth = observation()
                    assert fresh["epoch"] != info["epoch"] and not old_path.exists()
                    code, value = get(fresh, fresh_auth, "/v1/session/events", first["id"])
                    assert code == 409 and value["reason"] == "epoch_changed"
                    assert get(fresh, auth)[0] == 401 and len(calls) == 2
                    cli("stop", identifier, "--jsonl")
                    assert not Path(fresh["headers_file"]).exists()
                    disabled = json.loads(cli("new", *backend, "--model", "fixture", "--detach", "--jsonl").stdout)["id"]
                    cli("observer", disabled, "--jsonl", expected=1)
                    cli("stop", disabled, "--jsonl")
                    assert len(calls) == 2
                else:
                    assert not Path(info["headers_file"]).exists()
                for connection, client in clients: client.close(); connection.close()
                clients.clear()
                assert not failures, failures
                diagnostic.seek(0)
                text = diagnostic.read()
                if variant == "native":
                    assert "authorize one retirement retry" in text
                    assert "retained_model_close_failure" in text
                else:
                    assert not text
            finally:
                release.set(); gate.touch()
                for connection, client in clients: client.close(); connection.close()
                if terminal:
                    pid, fd = terminal
                    os.close(fd)
                    try: os.kill(pid, signal.SIGTERM); os.waitpid(pid, 0)
                    except ProcessLookupError: pass
                if process and process.poll() is None:
                    process.terminate()
                    try: process.wait(timeout=8)
                    except subprocess.TimeoutExpired: process.kill(); process.wait(timeout=5)
                if variant == "tmux":
                    if identifier:
                        subprocess.run([binary, "stop", identifier, "--state-dir", str(state)], env=environment,
                                       cwd=project, capture_output=True, timeout=8)
                    tag = hashlib.sha256(str(state.resolve()).encode()).hexdigest()[:16]
                    subprocess.run([tmux, "-S", f"/tmp/lie-agent-{os.getuid()}/{tag}-tmux.sock", "kill-server"],
                                   capture_output=True, timeout=5)
                for path in header_files:
                    if path.exists(): path.unlink()
                diagnostic.seek(0)
                text = diagnostic.read()
                assert not any(s in text for s in ("AddressSanitizer", "LeakSanitizer", "runtime error:")), text
finally:
    release.set()
    server.shutdown()
    thread.join(timeout=5)
    assert not thread.is_alive()
    server.server_close()
print("Actual owner SSE, held-job progress, durable sequence/data and epoch/credential retirement pass (CPU fixtures).")
