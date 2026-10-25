# SPDX-License-Identifier: MIT
"""Owned journals, local HTTP fixtures and optional real private tmux lifecycle."""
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
environment = dict(os.environ, TERM="xterm-256color", GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_NOSYSTEM="1")
if tmux:
    environment["LIE_AGENT_TMUX"] = tmux
calls, failures = [], []


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        try:
            calls.append(json.loads(self.rfile.read(int(self.headers["Content-Length"]))))
            frames = [{"choices": [{"index": 0, "delta": {"content": "Lifecycle fixture complete."}, "finish_reason": None}]},
                      {"choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}]
            body = b"".join(b"data: "+json.dumps(frame).encode()+b"\n\n" for frame in frames)+b"data: [DONE]\n\n"
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except Exception as error:
            failures.append(repr(error))
            self.close_connection = True


def eventually(function, timeout=8):
    deadline = time.monotonic()+timeout
    last = None
    while time.monotonic() < deadline:
        last = function()
        if last:
            return last
        time.sleep(0.025)
    raise AssertionError(("Condition did not complete", last, failures))


server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
thread = threading.Thread(target=server.serve_forever)
thread.start()
try:
    with tempfile.TemporaryDirectory(prefix="lie-agent-lifecycle-cli-") as temporary:
        root = Path(temporary)
        project, peer, state = root / "project", root / "peer", root / "state"
        project.mkdir()
        peer.mkdir()
        child = project / "subfolder"
        child.mkdir()
        subprocess.run(["git", "init", "-q", str(project)], env=environment, check=True, capture_output=True)
        common = ["--endpoint", f"http://127.0.0.1:{server.server_port}/v1/chat/completions", "--model", "fixture", "--max-tokens", "64"]
        tag = hashlib.sha256(str(state).encode()).hexdigest()[:16]
        socket_path = Path(f"/tmp/lie-agent-{os.getuid()}/{tag}-tmux.sock")
        personal = root / "personal.sock"

        def run(*args, expected=0, cwd=project):
            result = subprocess.run([binary, *args, "--state-dir", str(state)], cwd=cwd, env=environment,
                                    capture_output=True, text=True, timeout=15)
            assert result.returncode == expected, (args, result.returncode, result.stdout[-3000:], result.stderr, failures)
            assert "AddressSanitizer" not in result.stderr and "runtime error:" not in result.stderr, result.stderr
            return result

        def value(*args, **kwargs):
            return json.loads(run(*args, "--jsonl", **kwargs).stdout)

        def rows(cwd=project):
            return [json.loads(line) for line in run("sessions", "--jsonl", cwd=cwd).stdout.splitlines()]

        def status(identifier):
            return next(row for row in rows() if row["id"] == identifier)

        def create(cwd=project):
            events = [json.loads(line) for line in run("run", *common, "--prompt", "Inspect lifecycle", "--jsonl", cwd=cwd).stdout.splitlines()]
            return events[0]["session"]

        def removed(identifier, cwd=project):
            receipt = value("remove", identifier, cwd=cwd)
            assert receipt["schema"] == 1 and receipt["session"] == identifier and receipt["data_removed"]
            assert receipt["planned_logical_bytes"] > 0
            assert not (state / "sessions" / identifier).exists()
            assert value("remove", identifier, cwd=cwd) == receipt
            return receipt

        def age(identifier, created, activity):
            journal = state / "sessions" / identifier / "journal.sqlite"
            with sqlite3.connect(journal) as db:
                snapshot = json.loads(db.execute("SELECT value FROM metadata WHERE key='snapshot'").fetchone()[0])
                snapshot["updated_ms"] = activity
                db.execute("UPDATE metadata SET value=? WHERE key='snapshot'", (json.dumps(snapshot),))
                db.execute("UPDATE events SET at_ms=?", (activity,))
            with sqlite3.connect(state / "index.sqlite") as db:
                db.execute("UPDATE sessions SET created_ms=? WHERE id=?", (created, identifier))

        def tmux_run(*args, server_path=socket_path, expected=0):
            result = subprocess.run([tmux, "-S", str(server_path), *args], env=environment,
                                    capture_output=True, text=True, timeout=5)
            assert result.returncode == expected, (args, result.returncode, result.stdout, result.stderr)
            return result.stdout.strip()

        def stop(identifier):
            run("stop", identifier)
            try:
                eventually(lambda: tmux_run("display-message", "-p", "-t", "=lie_"+identifier+":", "#{pane_dead}") == "1")
            except AssertionError:
                print("TERMINAL DIAGNOSTIC", tmux_run("list-panes", "-a", "-F", "#{session_name}|#{pane_id}|#{pane_dead}|#{pane_pid}|#{pane_current_command}"),
                      tmux_run("display-message", "-p", "-t", "=lie_"+identifier, "#{session_name}|#{pane_id}|#{pane_dead}"), status(identifier), flush=True)
                raise

        try:
            identifier = create()
            assert rows(child)[0]["id"] == identifier
            assert not rows(peer)
            run("remove", identifier, cwd=peer, expected=1)
            before = len(calls)
            removed(identifier, cwd=child)
            run("run", *common, "--session", identifier, "--jsonl", expected=1)
            run("resume", identifier, "--detach", expected=1)
            run("_serve", "--session", identifier, expected=1)
            assert not (state / "sessions" / identifier).exists() and len(calls) == before
            assert value("removals")["jobs"] == []
            run("retention", "--days", "3651", expected=2)
            run("remove", identifier, "--apply", expected=2)

            # Only the expired, ownerless session outside the keep set is removed.
            old, recent, newest = create(), create(), create()
            foreign = create(peer)
            now = int(time.time()*1000)
            age(old, 1, now-3*86400000)
            age(recent, 2, now)
            age(newest, 3, now-3*86400000)
            disabled = value("retention", "--apply")
            assert disabled["policy"]["days"] == 0 and not any(row["eligible"] for row in disabled["sessions"])
            preview = value("retention", "--days", "1", "--keep", "1")
            assert not preview["apply"] and {row["id"] for row in preview["sessions"] if row["eligible"]} == {old}
            assert (state / "sessions" / old).is_dir()
            applied = value("retention", "--apply")
            assert {row["id"] for row in applied["sessions"] if "receipt" in row} == {old}
            assert (state / "sessions" / recent).is_dir() and (state / "sessions" / newest).is_dir()
            assert rows(peer)[0]["id"] == foreign and value("retention", cwd=peer)["policy"]["days"] == 0
            value("retention", "--days", "0")
            removed(recent)
            removed(newest)
            removed(foreign, peer)

            if tmux:
                # An unrelated personal server and a second managed owner survive.
                tmux_run("-f", "/dev/null", "new-session", "-d", "-s", "personal", "/bin/sleep", "60", server_path=personal)
                live = value("new", *common, "--prompt", "Persistent lifecycle", "--detach")["id"]
                eventually(lambda: status(live)["state"] == "idle")
                witness = value("new", *common, "--detach")["id"]
                owner = status(live)
                run("remove", live, expected=1)
                assert status(live)["nonce"] == owner["nonce"] and status(live)["live_verified"]
                stop(live)
                target = "=lie_"+live+":"

                # Extra windows or a live replacement process refuse all deletion.
                extra = tmux_run("new-window", "-d", "-P", "-F", "#{window_id}", "-t", target, "/bin/sleep", "60")
                run("remove", live, expected=1)
                assert (state / "sessions" / live).is_dir() and value("removals")["jobs"] == []
                tmux_run("kill-window", "-t", extra)  # owned fixture only
                tmux_run("respawn-pane", "-t", target, "/bin/sleep", "60")
                run("remove", live, expected=1)
                assert tmux_run("display-message", "-p", "-t", target, "#{pane_dead}") == "0"
                tmux_run("respawn-pane", "-k", "-t", target, "/bin/true")  # replace owned sleep only
                eventually(lambda: tmux_run("display-message", "-p", "-t", target, "#{pane_dead}") == "1")
                removed(live)
                assert status(witness)["live_verified"]
                assert tmux_run("has-session", "-t", "=personal", server_path=personal) == ""

                # A stale launcher cannot resurrect a session withdrawn by removal.
                for _ in range(3):
                    racing = value("new", *common, "--detach")["id"]
                    stop(racing)
                    commands = [[binary, verb, racing, "--state-dir", str(state), *flags]
                                for verb, flags in (("resume", ["--detach", "--jsonl"]), ("remove", ["--jsonl"]))]
                    children = [subprocess.Popen(command, cwd=project, env=environment, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                                for command in commands]
                    results = [(*process.communicate(timeout=12), process.returncode) for process in children]
                    assert all(code in (0, 1) for _, _, code in results), results
                    assert sum(code == 0 for _, _, code in results) <= 1, results
                    if results[1][2] == 0:
                        assert not (state / "sessions" / racing).exists()
                        run("resume", racing, "--detach", expected=1)
                    else:
                        # A namespace-busy refusal permits an explicit later retry.
                        if status(racing)["owner_present"]:
                            assert status(racing)["live_verified"]
                            stop(racing)
                        removed(racing)
                stop(witness)
                removed(witness)
                assert not rows()
                assert tmux_run("has-session", "-t", "=personal", server_path=personal) == ""
            assert not failures
        finally:
            if tmux:
                for private_socket in (socket_path, personal):
                    if private_socket.exists():
                        subprocess.run([tmux, "-S", str(private_socket), "kill-server"], env=environment,
                                       capture_output=True, timeout=5)
finally:
    server.shutdown()
    server.server_close()
    thread.join()
print("Lifecycle passed: explicit removal, no resurrection, workspace retention and private tmux owner/dead-terminal checks.")
