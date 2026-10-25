# SPDX-License-Identifier: MIT
"""Real tmux/PTYS and an owned synthetic model. No GPU or installed service."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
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

binary, tmux = map(str, map(Path, sys.argv[1:3]))
binary, tmux = str(Path(binary).resolve()), str(Path(tmux).resolve())
environment = dict(os.environ, LIE_AGENT_TMUX=tmux, LIE_API_KEY="tmux-fixture-key", TERM="xterm-256color",
                   GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_NOSYSTEM="1")
requests = []
failures = []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        try:
            value = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            assert self.headers.get("Authorization") == "Bearer tmux-fixture-key"
            requests.append(value)
            results = [m for m in value["messages"] if m["role"] == "tool"]
            if not results:
                delta = {"tool_calls": [{"index": 0, "id": "persistent_command", "type": "function", "function": {
                    "name": "run_command", "arguments": json.dumps({"argv": ["/bin/sh", "-c", "while [ ! -f release.flag ]; do sleep .02; done; printf completed > completed.txt"], "timeout_ms": 6000})}}]}
                finish = "tool_calls"
            else:
                assert json.loads(results[-1]["content"])["exit_code"] == 0
                delta, finish = {"content": "Persistent command completed."}, "stop"
            frames = [{"choices": [{"index": 0, "delta": delta, "finish_reason": None}]},
                      {"choices": [{"index": 0, "delta": {}, "finish_reason": finish}]}]
            data = b"".join(b"data: "+json.dumps(f).encode()+b"\n\n" for f in frames)+b"data: [DONE]\n\n"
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
    raise AssertionError(f"Condition did not complete; last={last!r}")


server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
thread = threading.Thread(target=server.serve_forever)
thread.start()
clients = []
with tempfile.TemporaryDirectory(prefix="lie-agent-tmux-") as directory:
    root = Path(directory)
    project = root / "project $(touch unexpected)"
    project.mkdir()
    child = project / "subfolder"
    child.mkdir()
    state = root / "state"
    socket_path = None

    def run(*args, expected=0, cwd=project):
        command = [binary, *args, "--state-dir", str(state)]
        result = subprocess.run(command, cwd=cwd, env=environment, capture_output=True, text=True, timeout=12)
        assert result.returncode == expected, (command, result.returncode, result.stdout, result.stderr)
        assert "AddressSanitizer" not in result.stderr and "runtime error:" not in result.stderr, result.stderr
        return result

    def rows(cwd=project):
        return [json.loads(line) for line in run("sessions", "--jsonl", cwd=cwd).stdout.splitlines()]

    def status(identifier):
        return next(row for row in rows() if row["id"] == identifier)

    def terminal(args):
        pid, fd = pty.fork()
        if not pid:
            os.chdir(project)
            os.execve(binary, [binary, *args, "--state-dir", str(state)], environment)
        os.set_blocking(fd, False)
        clients.append([pid, fd])
        return clients[-1]

    def drain(client):
        output = b""
        while select.select([client[1]], [], [], 0)[0]:
            try:
                data = os.read(client[1], 65536)
                if not data:
                    break
                output += data
            except (BlockingIOError, OSError):
                break
        return output

    def detach(client):
        os.write(client[1], b"\x02d")
        eventually(lambda: os.waitpid(client[0], os.WNOHANG)[0] == client[0])
        os.close(client[1])
        clients.remove(client)

    def tmux_command(*args):
        result = subprocess.run([tmux, "-S", str(socket_path), *args], env=environment,
                                capture_output=True, text=True, timeout=8)
        assert result.returncode == 0, (args, result.stdout, result.stderr)
        return result.stdout

    try:
        subprocess.run(["git", "init", "-q", str(project)], env=environment, check=True)
        subprocess.run(["git", "-C", str(project), "-c", "user.name=Fixture", "-c", "user.email=fixture@example.invalid",
                        "-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null", "commit", "--allow-empty", "-qm", "fixture"],
                       env=environment, check=True, capture_output=True)
        other = root / "linked-worktree"
        subprocess.run(["git", "-C", str(project), "worktree", "add", "--detach", "-q", str(other)],
                       env=environment, check=True, capture_output=True)
        result = run("new", "--detach", "--jsonl", "--name", "persistent-check",
                     "--endpoint", f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                     "--model", "fixture", "--prompt", "Run the persistent check")
        started = json.loads(result.stdout)
        identifier = started["id"]
        tag = hashlib.sha256(str(state.resolve()).encode()).hexdigest()[:16]
        socket_path = Path(f"/tmp/lie-agent-{os.getuid()}/{tag}-tmux.sock")
        waiting = eventually(lambda: (s := status(identifier))["state"] == "waiting_approval" and s)
        assert waiting["live_verified"] is True and waiting["clients"] == 0
        assert len(rows(child)) == 1 and rows(other) == []
        assert not (project / "unexpected").exists()
        control_path = Path(f"/tmp/lie-agent-{os.getuid()}/{tag}-{identifier}.sock")
        with socket.socket(socket.AF_UNIX) as incomplete:
            incomplete.connect(str(control_path))
            incomplete.sendall(b'{"schema":')
            assert status(identifier)["live_verified"], "Incomplete client blocked live inspection"
        with socket.socket(socket.AF_UNIX) as invalid:
            invalid.settimeout(2)
            invalid.connect(str(control_path))
            invalid.sendall(b'{"op":"stop","op":"status"}\n')
            assert json.loads(invalid.recv(4096))["error"] == "invalid_request"
        assert status(identifier)["live_verified"]
        run("resume", identifier, "--detach", expected=1)
        attached = terminal(["attach", identifier])
        eventually(lambda: status(identifier)["clients"] == 1)
        eventually(lambda: "0" in tmux_command("list-clients", "-t", "lie_"+identifier, "-F", "#{client_readonly}").splitlines())
        drain(attached)
        os.write(attached[1], b"/approve command\n")
        running = eventually(lambda: (s := status(identifier))["state"] == "running" and s)
        assert running["nonce"] == waiting["nonce"] and running["pid"] == waiting["pid"]
        # Close the actual client terminal while the owned command is running.
        os.close(attached[1])
        eventually(lambda: os.waitpid(attached[0], os.WNOHANG)[0] == attached[0])
        clients.remove(attached)
        eventually(lambda: status(identifier)["clients"] == 0)
        assert not (project / "completed.txt").exists()
        (project / "release.flag").touch()
        eventually(lambda: (project / "completed.txt").exists())
        idle = eventually(lambda: (s := status(identifier))["state"] == "idle" and s)
        assert idle["pid"] == waiting["pid"] and idle["nonce"] == waiting["nonce"] and idle["clients"] == 0
        assert len(requests) == 2 and not failures, failures
        selector = terminal([])
        captured = bytearray()

        def selected_list():
            captured.extend(drain(selector))
            return b"persistent-check" in captured and b"Select a session" in captured

        eventually(selected_list)
        os.write(selector[1], b"1\n")
        eventually(lambda: status(identifier)["clients"] == 1)
        observer = terminal(["attach", identifier])
        eventually(lambda: status(identifier)["clients"] == 2)
        flags = tmux_command("list-clients", "-t", "lie_"+identifier, "-F", "#{client_readonly}").splitlines()
        assert sorted(flags) == ["0", "1"], flags
        transfer = terminal(["attach", identifier, "--take-control"])
        eventually(lambda: status(identifier)["clients"] == 1)
        eventually(lambda: tmux_command("list-clients", "-t", "lie_"+identifier, "-F", "#{client_readonly}").strip() == "0")
        for old in (observer, selector):
            eventually(lambda old=old: os.waitpid(old[0], os.WNOHANG)[0] == old[0])
            os.close(old[1])
            clients.remove(old)
        detach(transfer)
        run("stop", identifier, "--jsonl")
        stopped = status(identifier)
        assert stopped["state"] == "stopped" and not stopped["owner_present"] and not stopped["live_verified"]
        eventually(lambda: tmux_command("display-message", "-p", "-t", "lie_"+identifier, "#{pane_dead}").strip() == "1")
        assert tmux_command("display-message", "-p", "-t", "lie_"+identifier, "#{pane_dead_status}").strip() == "0"
        # A stale snapshot is not process liveness. Both racing resume clients
        # target the same retained pane without tmux's destructive -k option.
        with sqlite3.connect(state / "sessions" / identifier / "journal.sqlite") as db:
            stale = {"session": identifier, "state": "running", "nonce": waiting["nonce"], "updated_ms": 1}
            db.execute("UPDATE metadata SET value=? WHERE key='snapshot'", (json.dumps(stale),))
        assert status(identifier)["state"] == "failed" and not status(identifier)["live_verified"]
        arguments = [binary, "resume", identifier, "--detach", "--jsonl", "--state-dir", str(state)]
        racers = [subprocess.Popen(arguments, cwd=project, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(2)]
        race_results = [(p.returncode, out, err) for p in racers for out, err in [p.communicate(timeout=12)]]
        assert sorted(code for code, _, _ in race_results) == [0, 1], race_results
        resumed = status(identifier)
        assert resumed["live_verified"] and resumed["nonce"] != waiting["nonce"] and len(requests) == 2
        control = Path(f"/tmp/lie-agent-{os.getuid()}/{tag}-{identifier}.sock")
        with socket.socket(socket.AF_UNIX) as connection:
            connection.settimeout(2)
            connection.connect(str(control))
            connection.sendall((json.dumps({"schema": 1, "op": "stop", "session": identifier, "nonce": waiting["nonce"]})+"\n").encode())
            assert json.loads(connection.recv(4096))["error"] == "stale_incarnation"
        assert status(identifier)["live_verified"]
        run("stop", identifier)
        captured = tmux_command("capture-pane", "-p", "-S", "-100", "-t", "lie_"+identifier)
        assert "AddressSanitizer" not in captured and "runtime error:" not in captured, captured
        # Stop must remain responsive while an owned tool process is waiting.
        busy_result = run("new", "--detach", "--jsonl", "--name", "cancel-owned-command", "--allow-command",
                          "--endpoint", f"http://127.0.0.1:{server.server_port}/v1/chat/completions",
                          "--model", "fixture", "--prompt", "Run a cancellable check", cwd=other)
        busy_id = json.loads(busy_result.stdout)["id"]
        def tool_running():
            with sqlite3.connect(state / "sessions" / busy_id / "journal.sqlite") as db:
                dispatched = db.execute("SELECT COUNT(*) FROM effects WHERE state='dispatched'").fetchone()[0]
            return dispatched and next(row for row in rows(other) if row["id"] == busy_id)["state"] == "running"

        eventually(tool_running)
        run("stop", busy_id, "--jsonl", cwd=other)
        assert not (other / "completed.txt").exists()
        with sqlite3.connect(state / "sessions" / busy_id / "journal.sqlite") as db:
            result = db.execute("SELECT result FROM effects WHERE state='completed'").fetchone()
            assert result and json.loads(result[0])["cancelled"] is True
            assert db.execute("SELECT COUNT(*) FROM effects WHERE state!='completed'").fetchone()[0] == 0
        for path in state.rglob("*"):
            if path.is_file():
                assert b"tmux-fixture-key" not in path.read_bytes(), path
    except BaseException:
        if socket_path and socket_path.exists():
            for diagnostic in [("show-hooks", "-g", "client-attached"), ("show-messages",), ("list-clients", "-F", "#{client_name}:#{client_readonly}"),
                               ("capture-pane", "-p", "-S", "-100", "-t", "lie_"+identifier)]:
                try:
                    output = tmux_command(*diagnostic)
                    if diagnostic == ("show-messages",):
                        output = "\n".join(line for line in output.splitlines() if "list-clients" not in line)
                    print("TMUX DIAGNOSTIC", diagnostic, output[-6000:], flush=True)
                except Exception as error:
                    print("TMUX DIAGNOSTIC unavailable", repr(error), flush=True)
        raise
    finally:
        for pid, fd in clients:
            try:
                os.close(fd)
            except OSError:
                pass
            try:
                os.kill(pid, signal.SIGTERM)
                os.waitpid(pid, 0)
            except ProcessLookupError:
                pass
        if socket_path is None and state.exists():
            tag = hashlib.sha256(str(state.resolve()).encode()).hexdigest()[:16]
            socket_path = Path(f"/tmp/lie-agent-{os.getuid()}/{tag}-tmux.sock")
        if socket_path and socket_path.exists():
            subprocess.run([tmux, "-S", str(socket_path), "kill-server"], env=environment,
                           stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=5)
        server.shutdown()
        server.server_close()
        thread.join()
print("Real tmux passed: approval, terminal close, live work, selector, observers, separate worktrees, stop, resume and stale nonce refusal.")
