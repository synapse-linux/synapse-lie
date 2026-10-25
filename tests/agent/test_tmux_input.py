# SPDX-License-Identifier: MIT
"""Real PTYs: concurrent attach, observer input and managed session navigation."""
import hashlib
import json
import os
from pathlib import Path
import pty
import select
import shlex
import signal
import sqlite3
import subprocess
import sys
import tempfile
import time

binary, tmux = (str(Path(arg).resolve()) for arg in sys.argv[1:3])
environment = dict(os.environ, LIE_AGENT_TMUX=tmux, TERM="xterm-256color",
                   GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_NOSYSTEM="1")
environment.pop("TMUX", None)
environment.pop("TMUX_PANE", None)


def eventually(function, timeout=8):
    deadline = time.monotonic()+timeout
    last = None
    while time.monotonic() < deadline:
        last = function()
        if last:
            return last
        time.sleep(0.025)
    raise AssertionError(("Condition did not complete", last))


with tempfile.TemporaryDirectory(prefix="lie-agent-tmux-input-") as directory:
    root = Path(directory)
    project, state = root / "project with 'quotes'", root / "state"
    project.mkdir()
    tag = hashlib.sha256(str(state).encode()).hexdigest()[:16]
    socket_path = Path(f"/tmp/lie-agent-{os.getuid()}/{tag}-tmux.sock")
    clients = []

    def agent(*args, expected=0):
        result = subprocess.run([binary, *args, "--state-dir", str(state)], cwd=project, env=environment,
                                capture_output=True, text=True, timeout=12)
        assert result.returncode == expected, (args, result.returncode, result.stdout, result.stderr)
        assert "AddressSanitizer" not in result.stderr and "runtime error:" not in result.stderr, result.stderr
        return result.stdout

    def command(*args):
        result = subprocess.run([tmux, "-S", str(socket_path), *args], env=environment,
                                capture_output=True, text=True, timeout=8)
        assert result.returncode == 0, (args, result.returncode, result.stdout, result.stderr)
        return result.stdout.strip()

    def status(identifier):
        return next(row for line in agent("sessions", "--jsonl").splitlines()
                    if (row := json.loads(line))["id"] == identifier)

    def flags(identifier):
        text = command("list-clients", "-t", "lie_"+identifier, "-F", "#{client_name}|#{client_readonly}")
        return dict(line.split("|") for line in text.splitlines())

    def terminal(identifier, take=False, gate=None):
        pid, fd = pty.fork()
        if not pid:
            os.chdir(project)
            for _, inherited in clients:
                os.close(inherited)
            if gate is not None:
                os.read(gate, 1)
                os.close(gate)
            os.execve(binary, [binary, "attach", identifier, "--state-dir", str(state),
                              *( ["--take-control"] if take else [])], environment)
        os.set_blocking(fd, False)
        value = [pid, fd]
        clients.append(value)
        return value

    def drain(client):
        data = bytearray()
        while select.select([client[1]], [], [], 0)[0]:
            try:
                part = os.read(client[1], 65536)
                if not part:
                    break
                data.extend(part)
            except (OSError, BlockingIOError):
                break
        return bytes(data)

    def close(client):
        os.close(client[1])
        eventually(lambda: os.waitpid(client[0], os.WNOHANG)[0] == client[0])
        clients.remove(client)

    def exited(client):
        eventually(lambda: os.waitpid(client[0], os.WNOHANG)[0] == client[0])
        os.close(client[1])
        clients.remove(client)

    def messages(identifier):
        with sqlite3.connect(state / "sessions" / identifier / "journal.sqlite") as db:
            return db.execute("SELECT count(*) FROM events WHERE kind='message'").fetchone()[0]

    def shell(identifier):
        return command("new-window", "-P", "-F", "#{pane_id}", "-t", "=lie_"+identifier+":", "-c", str(project), "/bin/sh")

    def switch(pane, target, label, actor=None, take=False, expected=0):
        marker = root / label
        argv = [binary, "attach", target, "--state-dir", str(state), *( ["--take-control"] if take else [])]
        line = shlex.join(argv)+"; printf '%s' \"$?\" > "+shlex.quote(str(marker))
        if actor is not None:
            command("select-window", "-t", pane)
            drain(actor)
            os.write(actor[1], (line+"\n").encode())
        else:
            # Test-only owned terminal process, without any writable client.
            source = command("display-message", "-p", "-t", pane, "#{session_name}")
            command("new-window", "-d", "-t", "="+source+":", "-c", str(project), "/bin/sh", "-c", line)
        eventually(lambda: marker.exists() and marker.read_text() == str(expected))

    try:
        common = ["--detach", "--jsonl", "--model", "fixture", "--endpoint", "http://127.0.0.1:1/unused"]
        first = json.loads(agent("new", *common))["id"]
        second = json.loads(agent("new", *common))["id"]
        initial = {identifier: status(identifier) for identifier in (first, second)}

        # A single release barrier makes all four first clients eligible at once.
        for _ in range(3):
            read_fd, write_fd = os.pipe()
            racers = [terminal(first, gate=read_fd) for _ in range(4)]
            os.close(read_fd)
            os.write(write_fd, b"go!!")
            os.close(write_fd)
            eventually(lambda: len(flags(first)) == 4)
            observed = flags(first)
            assert sorted(observed.values()) == ["0", "1", "1", "1"], observed
            for client in racers:
                drain(client)
            for client in racers:
                close(client)
            eventually(lambda: not flags(first))
            assert status(first)["nonce"] == initial[first]["nonce"]

        owner = terminal(first)
        eventually(lambda: list(flags(first).values()) == ["0"])
        owner_name = next(iter(flags(first)))
        drain(owner)
        os.write(owner[1], b"\x02)")
        eventually(lambda: flags(second) == {owner_name: "0"} and not flags(first))
        drain(owner)
        os.write(owner[1], b"\x02L")
        eventually(lambda: flags(first) == {owner_name: "0"} and not flags(second))
        drain(owner)
        os.write(owner[1], b"\x02(")
        eventually(lambda: flags(second) == {owner_name: "0"} and not flags(first))
        drain(owner)
        os.write(owner[1], b"\x02)")
        eventually(lambda: flags(first) == {owner_name: "0"} and not flags(second))
        peer = terminal(second)
        eventually(lambda: list(flags(second).values()) == ["0"])
        peer_name = next(iter(flags(second)))
        drain(owner)
        os.write(owner[1], b"\x02s")
        eventually(lambda: command("display-message", "-p", "-t", "=lie_"+first+":", "#{pane_in_mode}") == "1")
        drain(owner)
        # The default session chooser is ordered by creation index. Its native
        # g/j keys select the second session without terminal escape assumptions.
        os.write(owner[1], b"gj\r")
        eventually(lambda: flags(second) == {owner_name: "1", peer_name: "0"} and not flags(first))
        close(owner)
        close(peer)
        eventually(lambda: not flags(first) and not flags(second))
        assert messages(first) == messages(second) == 0
        owner = terminal(first)
        peer = terminal(second)
        eventually(lambda: list(flags(first).values()) == ["0"] and list(flags(second).values()) == ["0"])
        owner_name = next(iter(flags(first)))
        peer_name = next(iter(flags(second)))
        first_shell = shell(first)
        switch(first_shell, second, "switch-occupied", actor=owner)
        eventually(lambda: flags(second) == {owner_name: "1", peer_name: "0"})
        assert not flags(first)

        # A switched observer cannot inject a prompt through its terminal.
        drain(owner)
        before = messages(second)
        os.write(owner[1], b"observer input must never reach the agent\n")
        time.sleep(0.08)
        assert messages(second) == before and status(second)["state"] == "idle"

        second_shell = shell(second)
        switch(second_shell, first, "switch-unoccupied", actor=peer)
        eventually(lambda: flags(first) == {peer_name: "0"} and flags(second) == {owner_name: "1"})

        # Observers remain observers until an explicit transfer; a normal attach
        # cannot silently steal input from an already attached observer set.
        observer = terminal(second)
        eventually(lambda: len(flags(second)) == 2)
        assert all(flag == "1" for flag in flags(second).values())
        transfer = terminal(second, take=True)
        eventually(lambda: len(flags(second)) == 1 and list(flags(second).values()) == ["0"])
        transfer_name = next(iter(flags(second)))
        exited(owner)
        exited(observer)

        # Managed takeover detaches only destination clients, and preserves the
        # original client/process across the transition without nested tmux.
        switch(first_shell, second, "switch-take-control", actor=peer, take=True)
        eventually(lambda: flags(second) == {peer_name: "0"})
        assert transfer_name != peer_name
        exited(transfer)
        assert not flags(first)
        observer = terminal(second)
        eventually(lambda: len(flags(second)) == 2)
        switch(second_shell, second, "same-session-take-control", actor=peer, take=True)
        eventually(lambda: flags(second) == {peer_name: "0"})
        exited(observer)

        # Losing the controller leaves observers read-only until explicit
        # takeover; the launcher's source selection fails closed without one.
        observer = terminal(second)
        eventually(lambda: len(flags(second)) == 2)
        close(peer)
        eventually(lambda: len(flags(second)) == 1 and list(flags(second).values()) == ["1"])
        switch(second_shell, first, "no-source-controller", expected=1)
        assert not flags(first) and list(flags(second).values()) == ["1"]
        close(observer)
        for identifier in (first, second):
            assert status(identifier)["pid"] == initial[identifier]["pid"]
            assert status(identifier)["nonce"] == initial[identifier]["nonce"]
            with sqlite3.connect(state / "sessions" / identifier / "journal.sqlite") as db:
                source_messages = db.execute("SELECT data FROM events WHERE kind='message'").fetchall()
            assert status(identifier)["state"] == "idle" and not source_messages, (identifier, status(identifier), source_messages)
            capture = command("capture-pane", "-p", "-S", "-100", "-t", "=lie_"+identifier+":0")
            assert "AddressSanitizer" not in capture and "runtime error:" not in capture, capture
            agent("stop", identifier)
    except BaseException:
        if socket_path.exists():
            for diagnostic in (("list-clients", "-F", "#{client_name}|#{client_session}|#{client_readonly}"), ("show-messages",)):
                try:
                    output = command(*diagnostic)
                    if diagnostic == ("show-messages",):
                        output = "\n".join(line for line in output.splitlines() if "list-clients" not in line)
                    print("INPUT DIAGNOSTIC", diagnostic, output[:8000], flush=True)
                except Exception as error:
                    print("INPUT DIAGNOSTIC unavailable", repr(error), flush=True)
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
        if socket_path.exists():
            subprocess.run([tmux, "-S", str(socket_path), "kill-server"], env=environment, capture_output=True, timeout=5)
print("Real tmux input passed: simultaneous first clients, protected observers, managed switches and explicit transfer without replay.")
