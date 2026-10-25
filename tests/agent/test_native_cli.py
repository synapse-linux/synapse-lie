# SPDX-License-Identifier: MIT
"""The actual CLI/owner code linked to our synthetic executor; NOT-INFERENCE."""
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
import time

fixture, product = (str(Path(arg).resolve()) for arg in sys.argv[1:3])
tmux = str(Path(sys.argv[3]).resolve()) if len(sys.argv) > 3 else None
env = dict(os.environ, TERM="xterm-256color", GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_NOSYSTEM="1")
for key in ("TMUX", "TMUX_PANE", "LIE_AGENT_BACKEND", "LIE_AGENT_ENDPOINT", "LIE_AGENT_MODEL", "LIE_AGENT_MODEL_PATH",
            "LIE_AGENT_FIXTURE_RETAIN_MODEL_CLOSE", "LIE_AGENT_FIXTURE_PREFILL_GATE"):
    env.pop(key, None)
if tmux:
    env["LIE_AGENT_TMUX"] = tmux
native = ["--backend", "native", "--model", "fixture", "--model-path", ":fixture:",
          "--context", "8192", "--chunk", "2", "--max-tokens", "512"]


def eventually(function, timeout=10):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = function()
        if last:
            return last
        time.sleep(0.03)
    raise AssertionError(f"Condition did not complete: {last!r}")


with tempfile.TemporaryDirectory(prefix="lie-agent-native-cli-") as directory:
    root = Path(directory)
    project = root / "project with 'quotes'"
    project.mkdir()
    (project / "fixture.txt").write_text("NATIVE-CPU-FIXTURE\n")
    (project / "AGENTS.md").write_text("Native fixture guidance: preserve the temporary source.\n")
    clients, servers, children = [], [], []

    def run(state, *args, expected=0, executable=fixture, extra=None, cwd=project):
        result = subprocess.run([executable, *args, "--state-dir", str(state)], cwd=cwd,
                                env=dict(env, **(extra or {})), capture_output=True, text=True, timeout=14)
        assert result.returncode == expected, (args, result.returncode, result.stdout, result.stderr)
        assert "AddressSanitizer" not in result.stderr and "runtime error:" not in result.stderr, result.stderr
        return result

    def rows(state):
        return [json.loads(line) for line in run(state, "sessions", "--jsonl").stdout.splitlines()]

    def status(state, identifier):
        return next(row for row in rows(state) if row["id"] == identifier)

    def database(state, identifier, sql):
        with sqlite3.connect(state / "sessions" / identifier / "journal.sqlite") as db:
            return db.execute(sql).fetchall()

    def retirement(state, identifier):
        data = database(state, identifier, "SELECT data FROM events WHERE kind='native.retirement' ORDER BY seq DESC LIMIT 1")
        return json.loads(data[0][0]) if data else None

    def terminal(state, identifier):
        pid, fd = pty.fork()
        if not pid:
            os.chdir(project)
            os.execve(fixture, [fixture, "attach", identifier, "--state-dir", str(state)], env)
        os.set_blocking(fd, False)
        clients.append([pid, fd])
        return clients[-1]

    def close_terminal(client):
        os.close(client[1])
        eventually(lambda: os.waitpid(client[0], os.WNOHANG)[0] == client[0])
        clients.remove(client)

    def tmux_socket(state):
        tag = hashlib.sha256(str(state.resolve()).encode()).hexdigest()[:16]
        path = Path(f"/tmp/lie-agent-{os.getuid()}/{tag}-tmux.sock")
        if path not in servers:
            servers.append(path)
        return path

    def capture(state, identifier):
        result = subprocess.run([tmux, "-S", str(tmux_socket(state)), "capture-pane", "-p", "-S", "-200", "-t", "lie_"+identifier],
                                env=env, capture_output=True, text=True, timeout=8)
        assert result.returncode == 0, result.stderr
        assert "AddressSanitizer" not in result.stdout and "runtime error:" not in result.stdout, result.stdout
        return result.stdout

    try:
        if not tmux:
            rejected = run(root / "unavailable", "run", *native, "--prompt", "Never load a fixture in the product",
                           expected=2, executable=product)
            assert "unavailable" in rejected.stderr
            state = root / "foreground"
            result = run(state, "run", *native, "--prompt", "AGENT-NATIVE-SCRIPT", "--jsonl")
            events = [json.loads(line) for line in result.stdout.splitlines()]
            assert all(e["data"]["backend"] == "native-fixture" and not e["data"]["native_inference"]
                       for e in events if e["type"] == "run.started")
            assert [e["type"] for e in events].count("tool.finished") == 1
            identifier = events[0]["session"]
            final = retirement(state, identifier)
            assert final["model_retired"] and not final["lease_held"]
            assert final["operations"] == 2 and final["synthetic"]
            assert events[-1]["type"] == "native.retirement" and events[-1]["run"] is None
            assert events[-1]["data"]["process_exit_code"] == 0

            # A retained model close keeps the foreground process alive and
            # owned; a second explicit signal authorizes exactly one retry.
            state = root / "foreground-retained"
            process = subprocess.Popen([fixture, "run", *native, "--prompt", "AGENT-NATIVE-SCRIPT", "--jsonl", "--state-dir", str(state)],
                                       cwd=project, env=dict(env, LIE_AGENT_FIXTURE_RETAIN_MODEL_CLOSE="1"),
                                       stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            children.append(process)
            def blocked_foreground():
                if not (state / "index.sqlite").exists():
                    return False
                sessions = rows(state)
                return sessions and (s := retirement(state, sessions[0]["id"])) and s["retirement_blocked"]
            eventually(blocked_foreground)
            assert process.poll() is None
            process.send_signal(signal.SIGINT)
            out, err = process.communicate(timeout=10)
            assert process.returncode == 1 and "synthetic_retained_model_close_failure" in err, (out, err)
            assert "AddressSanitizer" not in err and "runtime error:" not in err, err
            assert json.loads(out.splitlines()[-1])["data"]["process_exit_code"] == 1
            identifier = rows(state)[0]["id"]
            final = retirement(state, identifier)
            assert final["model_retired"] and not final["lease_held"] and "error" in final
        else:
            state, gate = root / "persistent", root / "prefill.release"
            created = run(state, "new", *native, "--detach", "--jsonl", "--prompt", "AGENT-NATIVE-SCRIPT",
                          extra={"LIE_AGENT_FIXTURE_PREFILL_GATE": str(gate)})
            identifier = json.loads(created.stdout)["id"]
            tmux_socket(state)
            eventually(lambda: Path(str(gate)+".entered").exists())
            running = status(state, identifier)
            assert running["state"] == "running" and running["native"]["lease_held"] and running["native"]["synthetic"]
            client = terminal(state, identifier)
            eventually(lambda: status(state, identifier)["clients"] == 1)
            close_terminal(client)
            eventually(lambda: status(state, identifier)["clients"] == 0)
            assert status(state, identifier)["state"] == "running"
            gate.touch()
            idle = eventually(lambda: (s := status(state, identifier))["state"] == "idle" and s)
            assert idle["pid"] == running["pid"] and idle["nonce"] == running["nonce"]
            assert idle["native"]["state"] == "ready" and idle["native"]["operations"] == 2
            # The native lease is independent of workspace/session identity.
            other = root / "other-workspace"
            other.mkdir()
            busy = run(state, "run", *native, "--prompt", "Another native owner", expected=1, cwd=other)
            assert "already owned" in busy.stderr
            client = terminal(state, identifier)
            eventually(lambda: status(state, identifier)["clients"] == 1)
            # Drain the initial screen before submitting a follow-up.
            while select.select([client[1]], [], [], 0)[0]:
                try:
                    if not os.read(client[1], 65536):
                        break
                except (BlockingIOError, OSError):
                    break
            os.write(client[1], b"Follow up with the same native model\n")
            eventually(lambda: (s := status(state, identifier))["state"] == "idle" and s["native"]["operations"] == 3)
            assert status(state, identifier)["nonce"] == running["nonce"]
            close_terminal(client)
            run(state, "stop", identifier)
            assert retirement(state, identifier)["model_retired"]
            assert len(database(state, identifier, "SELECT operation FROM effects WHERE state='completed'")) == 1
            capture(state, identifier)
            run(state, "resume", identifier, "--detach")
            resumed = status(state, identifier)
            assert resumed["state"] == "idle" and resumed["nonce"] != running["nonce"]
            # Resume is lazy and does not reload/replay the prior prompt.
            assert "native" not in resumed
            run(state, "stop", identifier)

            state = root / "persistent-retained"
            created = run(state, "new", *native, "--detach", "--jsonl", "--prompt", "AGENT-NATIVE-SCRIPT",
                          extra={"LIE_AGENT_FIXTURE_RETAIN_MODEL_CLOSE": "1"})
            identifier = json.loads(created.stdout)["id"]
            path = tmux_socket(state)
            eventually(lambda: status(state, identifier)["state"] == "idle" and status(state, identifier).get("native", {}).get("operations") == 2)
            run(state, "stop", identifier, expected=4)
            blocked = status(state, identifier)
            assert blocked["live_verified"] and blocked["owner_present"] and blocked["state"] == "retirement_blocked"
            assert blocked["native"]["retirement_blocked"] and blocked["native"]["model_retained"] and blocked["native"]["lease_held"]
            run(state, "remove", identifier, expected=1)
            assert status(state, identifier)["nonce"] == blocked["nonce"] and status(state, identifier)["owner_present"]
            tag = hashlib.sha256(str(state.resolve()).encode()).hexdigest()[:16]
            control = Path(f"/tmp/lie-agent-{os.getuid()}/{tag}-{identifier}.sock")
            with socket.socket(socket.AF_UNIX) as connection:
                connection.settimeout(2)
                connection.connect(str(control))
                connection.sendall((json.dumps({"schema": 1, "op": "stop", "session": identifier, "nonce": "0"*32})+"\n").encode())
                assert json.loads(connection.recv(4096))["error"] == "stale_incarnation"
            assert status(state, identifier)["native"]["retirement_blocked"]
            run(state, "stop", identifier)
            assert not status(state, identifier)["owner_present"]
            final = retirement(state, identifier)
            assert final["model_retired"] and not final["lease_held"] and "synthetic_retained_model_close_failure" in final["error"]
            capture(state, identifier)
    finally:
        for pid, fd in clients:
            os.close(fd)
            try:
                os.kill(pid, signal.SIGTERM)
                os.waitpid(pid, 0)
            except ProcessLookupError:
                pass
        for process in children:
            if process.poll() is None:
                process.kill()
                process.communicate(timeout=5)
        for path in servers:
            if path.exists():
                subprocess.run([tmux, "-S", str(path), "kill-server"], env=env, capture_output=True, timeout=5)

print("Native CLI/host lifecycle passed with synthetic executor; no model inference or GPU.")
