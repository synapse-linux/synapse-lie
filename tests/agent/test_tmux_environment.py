# SPDX-License-Identifier: MIT
"""Owned tmux servers and real PTYs; no model, GPU, SSH service or installation."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import pty
import select
import shlex
import signal
import struct
import subprocess
import sys
import tempfile
import termios
import time

binary, tmux = (str(Path(arg).resolve()) for arg in sys.argv[1:3])
environment = dict(os.environ, LIE_AGENT_TMUX=tmux, TERM="xterm-256color",
                   GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_NOSYSTEM="1")
environment.pop("TMUX", None)
environment.pop("TMUX_PANE", None)


def eventually(function, timeout=8):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = function()
        if value:
            return value
        time.sleep(0.03)
    raise AssertionError("Condition did not complete")


with tempfile.TemporaryDirectory(prefix="lie-agent-tty-") as directory:
    root = Path(directory)
    project = root / "project with 'quotes' $(touch unexpected)"
    project.mkdir()
    state = root / "state"
    outer_socket = root / "personal.sock"
    tag = hashlib.sha256(str(state).encode()).hexdigest()[:16]
    managed_socket = Path(f"/tmp/lie-agent-{os.getuid()}/{tag}-tmux.sock")
    clients = []

    def agent(*args, expected=0, extra_env=None):
        result = subprocess.run([binary, *args, "--state-dir", str(state)], cwd=project,
                                env=dict(environment, **(extra_env or {})), capture_output=True,
                                text=True, timeout=12)
        assert result.returncode == expected, (args, result.returncode, result.stdout, result.stderr)
        assert "AddressSanitizer" not in result.stderr and "runtime error:" not in result.stderr, result.stderr
        return result

    def command(socket_path, *args):
        result = subprocess.run([tmux, "-S", str(socket_path), *args], env=environment,
                                capture_output=True, text=True, timeout=8)
        assert result.returncode == 0, (args, result.stdout, result.stderr)
        return result.stdout

    def status(identifier):
        return next(row for line in agent("sessions", "--jsonl").stdout.splitlines()
                    if (row := json.loads(line))["id"] == identifier)

    def terminal(argv):
        pid, fd = pty.fork()
        if not pid:
            os.chdir(project)
            os.execve(argv[0], argv, environment)
        os.set_blocking(fd, False)
        clients.append([pid, fd])
        return clients[-1]

    def drain(client):
        while select.select([client[1]], [], [], 0)[0]:
            try:
                if not os.read(client[1], 65536):
                    break
            except (BlockingIOError, OSError):
                break

    def close_terminal(client):
        os.close(client[1])
        eventually(lambda: os.waitpid(client[0], os.WNOHANG)[0] == client[0])
        clients.remove(client)

    try:
        # Missing/old tmux is diagnosed before a persistent session is created.
        missing = agent("new", "--detach", "--model", "fixture", "--endpoint", "http://127.0.0.1:1/unused",
                        expected=1, extra_env={"LIE_AGENT_TMUX": str(root / "absent-tmux")})
        assert "tmux 3.2 or newer is required" in missing.stderr
        obsolete = root / "old-tmux"
        obsolete.write_text("#!/bin/sh\nprintf 'tmux 3.1c\\n'\n")
        obsolete.chmod(0o700)
        old = agent("new", "--detach", "--model", "fixture", "--endpoint", "http://127.0.0.1:1/unused",
                    expected=1, extra_env={"LIE_AGENT_TMUX": str(obsolete)})
        assert "tmux 3.2 or newer is required" in old.stderr
        assert agent("sessions", "--jsonl").stdout == ""

        # Redirected default invocation lists sessions and never waits for input.
        assert "No sessions" in agent().stdout
        created = agent("new", "--detach", "--jsonl", "--name", "nested-terminal",
                        "--model", "fixture", "--endpoint", "http://127.0.0.1:1/unused")
        identifier = json.loads(created.stdout)["id"]
        initial = status(identifier)
        assert initial["live_verified"] and initial["state"] == "idle" and initial["clients"] == 0
        assert "nested-terminal" in agent().stdout
        refused = agent("attach", identifier, expected=1)
        assert "Attach requires a terminal" in refused.stderr
        assert status(identifier)["clients"] == 0

        # A personal tmux server gets a dedicated window; its existing window
        # and configuration remain present and the managed client is separate.
        command(outer_socket, "-f", "/dev/null", "new-session", "-d", "-s", "personal", "-n", "original",
                "-c", str(project), "/bin/sh")
        outer = terminal([tmux, "-S", str(outer_socket), "attach-session", "-t", "personal"])
        eventually(lambda: command(outer_socket, "display-message", "-p", "#{session_attached}").strip() == "1")
        shell_line = shlex.join([binary, "attach", identifier, "--state-dir", str(state)])
        command(outer_socket, "send-keys", "-t", "personal:original", "-l", shell_line)
        command(outer_socket, "send-keys", "-t", "personal:original", "Enter")
        attached = eventually(lambda: (s := status(identifier))["clients"] == 1 and s)
        assert attached["pid"] == initial["pid"] and attached["nonce"] == initial["nonce"]
        assert command(outer_socket, "list-windows", "-t", "personal", "-F", "#{window_name}").splitlines() == ["original", "lie-agent"]
        assert command(managed_socket, "list-clients", "-F", "#{client_readonly}").strip() == "0"
        assert not (project / "unexpected").exists()

        # Actual PTY resize reaches the managed pane through both tmux clients.
        fcntl.ioctl(outer[1], termios.TIOCSWINSZ, struct.pack("HHHH", 37, 109, 0, 0))
        eventually(lambda: command(managed_socket, "display-message", "-p", "-t", "lie_"+identifier,
                                   "#{pane_width}").strip() == "109")
        drain(outer)
        close_terminal(outer)
        eventually(lambda: command(outer_socket, "display-message", "-p", "#{session_attached}").strip() == "0")
        detached = status(identifier)
        assert detached["live_verified"] and detached["pid"] == initial["pid"] and detached["nonce"] == initial["nonce"]
        # The managed client itself remains attached inside personal tmux.
        # Reattaching the outer session reuses it; detaching that inner client
        # then returns to the original personal window.
        assert detached["clients"] == 1
        outer = terminal([tmux, "-S", str(outer_socket), "attach-session", "-t", "personal"])
        eventually(lambda: command(outer_socket, "display-message", "-p", "#{session_attached}").strip() == "1")
        command(outer_socket, "send-keys", "-t", "personal:lie-agent", "C-b", "d")
        eventually(lambda: status(identifier)["clients"] == 0)
        assert command(outer_socket, "list-windows", "-t", "personal", "-F", "#{window_name}").strip() == "original"
        close_terminal(outer)

        # An explicitly lost test-owned server is recovered from the journal;
        # no stale PID/snapshot is reported as a live owner and no model runs.
        command(managed_socket, "kill-server")
        eventually(lambda: not status(identifier)["owner_present"])
        assert not status(identifier)["live_verified"]
        agent("resume", identifier, "--detach")
        recovered = status(identifier)
        assert recovered["live_verified"] and recovered["state"] == "idle" and recovered["nonce"] != initial["nonce"]
        agent("stop", identifier)
        assert not status(identifier)["owner_present"]
        assert "AddressSanitizer" not in command(managed_socket, "capture-pane", "-p", "-t", "lie_"+identifier)
    finally:
        for pid, fd in clients:
            os.close(fd)
            try:
                os.kill(pid, signal.SIGTERM)
                os.waitpid(pid, 0)
            except ProcessLookupError:
                pass
        for socket_path in (outer_socket, managed_socket):
            if socket_path.exists():
                subprocess.run([tmux, "-S", str(socket_path), "kill-server"], env=environment,
                               capture_output=True, timeout=5)

print("Real tmux environment passed: missing/old binary, redirected input, personal server, nested attach, resize, terminal close and journal recovery.")
