# SPDX-License-Identifier: MIT
"""Actual C tool loop and owned HTTP/tmux; private RLIMIT_FSIZE fault only."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import base64
import hashlib
import json
import os
from pathlib import Path
import resource
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time

binary = str(Path(sys.argv[1]).resolve())
tmux = str(Path(sys.argv[2]).resolve()) if len(sys.argv) > 2 else None
env = dict(os.environ, TERM="xterm-256color", GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_NOSYSTEM="1")
for key in ("TMUX", "TMUX_PANE", "LIE_AGENT_BACKEND", "LIE_AGENT_ENDPOINT", "LIE_AGENT_MODEL", "LIE_AGENT_MODEL_PATH"):
    env.pop(key, None)
if tmux:
    env["LIE_AGENT_TMUX"] = tmux
requests, failures = [], []
LARGE = "Large UTF-8 café 🙂 source.\n" + "x"*100000 + "TAIL_MARKER_42\n"


def tool(identifier, name, arguments):
    return {"tool_calls": [{"index": 0, "id": identifier, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}]}


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def do_POST(self):
        try:
            request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(request)
            messages = request["messages"]
            users = [m["content"] for m in messages if m["role"] == "user"]
            replies = [json.loads(m["content"]) for m in messages if m["role"] == "tool"]
            finish = "tool_calls"
            if "Durable command output" in users:
                assert not replies
                script = "from pathlib import Path; import sys,time; p=Path('count.txt'); p.write_text(p.read_text()+'one' if p.exists() else 'one'); Path('command.entered').touch(); "
                # JSON escaping doubles these 64 KiB of actual command output,
                # leaving room for the journal under the separate file ceiling.
                script += "\nwhile not Path('command.release').exists(): time.sleep(.01)\nsys.stdout.write(chr(34)*65536)\n"
                delta = tool("persistent_command", "run_command", {"argv": [sys.executable, "-c", script], "timeout_ms": 12000})
            elif not replies:
                if "Reference commit fault" in users:
                    matched = False
                    for journal in state.glob("sessions/*/journal.sqlite"):
                        with sqlite3.connect(journal) as connection:
                            row = connection.execute("SELECT data FROM events WHERE kind='message' ORDER BY seq DESC LIMIT 1").fetchone()
                            if row and json.loads(row[0]).get("content") == "Reference commit fault":
                                connection.execute("CREATE TRIGGER fail_artifact_ref BEFORE INSERT ON artifact_refs BEGIN SELECT RAISE(FAIL,'injected reference commit failure'); END")
                                matched = True
                    assert matched
                delta = tool("large_file", "read_file", {"path": "large.txt"})
            elif len(replies) == 1:
                result = replies[0]
                assert result["external_result"] and not result["preview_complete"] and "content" not in result
                assert result["sha256"] == hashlib.sha256(LARGE.encode()).hexdigest()
                # The fixture inspects exact persisted bytes to choose an oracle
                # range. The model receives only the result reference/preview.
                session = next(state.joinpath("sessions").glob("*/artifacts/"+result["artifact"]["sha256"]))
                raw = session.read_bytes()
                assert hashlib.sha256(raw).hexdigest() == result["artifact"]["sha256"]
                assert json.loads(raw)["content"] == LARGE and len(raw) == result["artifact"]["bytes"]
                offset = raw.index(b"TAIL_MARKER_42")
                delta = tool("artifact_range", "read_artifact", {"sha256": result["artifact"]["sha256"], "offset": offset, "limit": 64})
            else:
                page = replies[-1]
                data = page["data"].encode() if page["encoding"] == "utf8" else base64.b64decode(page["data"])
                assert data.startswith(b"TAIL_MARKER_42") and page["registered"]
                delta, finish = {"content": "Read large output through the retained artifact."}, "stop"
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


def eventually(function, timeout=12):
    deadline = time.monotonic()+timeout
    while time.monotonic() < deadline:
        value = function()
        if value:
            return value
        time.sleep(0.03)
    raise AssertionError(("Condition did not complete", failures))


server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
thread = threading.Thread(target=server.serve_forever)
thread.start()
with tempfile.TemporaryDirectory(prefix="lie-agent-artifact-cli-") as directory:
    root = Path(directory)
    project, state = root / "project", root / "state"
    project.mkdir()
    (project / "large.txt").write_text(LARGE)
    (project / "AGENTS.md").write_text("Preserve project source and artifact identity.\n")
    endpoint = f"http://127.0.0.1:{server.server_port}/v1/chat/completions"
    common = ["--endpoint", endpoint, "--model", "fixture", "--max-tokens", "128"]
    tag = hashlib.sha256(str(state).encode()).hexdigest()[:16]
    socket_path = Path(f"/tmp/lie-agent-{os.getuid()}/{tag}-tmux.sock")

    def run(*args, expected=0):
        p = subprocess.run([binary, *args, "--state-dir", str(state)], cwd=project, env=env,
                           capture_output=True, text=True, timeout=18)
        assert p.returncode == expected, (args, p.returncode, p.stdout[-6000:], p.stderr, failures)
        assert "AddressSanitizer" not in p.stderr and "runtime error:" not in p.stderr, p.stderr
        return p

    def db(identifier, statement):
        with sqlite3.connect(state / "sessions" / identifier / "journal.sqlite") as connection:
            return connection.execute(statement).fetchall()

    def status(identifier):
        return next(row for line in run("sessions", "--jsonl").stdout.splitlines() if (row := json.loads(line))["id"] == identifier)

    def send(identifier, text):
        for args in (("send-keys", "-t", "lie_"+identifier, "-l", text), ("send-keys", "-t", "lie_"+identifier, "Enter")):
            p = subprocess.run([tmux, "-S", str(socket_path), *args], env=env, capture_output=True, timeout=5)
            assert p.returncode == 0

    try:
        if tmux:
            identifier = json.loads(run("new", *common, "--prompt", "Inspect large source", "--detach", "--jsonl").stdout)["id"]
            eventually(lambda: db(identifier, "SELECT count(*) FROM effects WHERE state='completed'")[0][0] == 2)
            eventually(lambda: status(identifier)["state"] == "idle")
        else:
            p = run("run", *common, "--prompt", "Inspect large source", "--jsonl")
            events = [json.loads(line) for line in p.stdout.splitlines()]
            identifier = events[0]["session"]
            assert len(requests) == 3 and sum(e["type"] == "tool.finished" for e in events) == 2
        rows = json.loads(run("artifacts", identifier, "--jsonl").stdout)
        assert len(rows["registered"]) == 1 and rows["registered"][0]["references"] == 1
        ref = rows["registered"][0]
        assert rows["limits"]["object_bytes"] == 8388608 and rows["limits"]["workspace_journal_quota_enforced"]
        blob = state / "sessions" / identifier / "artifacts" / ref["sha256"]
        original = blob.read_bytes()
        assert hashlib.sha256(original).hexdigest() == ref["sha256"] and json.loads(original)["content"] == LARGE
        assert db(identifier, "SELECT max(length(data)) FROM events WHERE kind='message'")[0][0] < 8192
        assert len(requests[1]["messages"][-1]["content"].encode()) < 8192
        sent = len(requests)
        page = json.loads(run("artifact", identifier, "--sha256", ref["sha256"], "--offset", "0", "--limit", "64", "--jsonl").stdout)
        assert page["schema"] == 1 and page["session"] == identifier
        assert page["registered"] and page["next_offset"] == 64 and len(requests) == sent
        run("artifact", identifier, "--sha256", ref["sha256"], "--limit", "4097", expected=2)
        if tmux:
            run("artifacts", identifier, "--prune", expected=1)
            run("stop", identifier)
        # A missing object blocks all new tool/model admission, yet its registry
        # remains inspectable. Restoring exact bytes permits explicit continuation.
        backup = root / "artifact-backup"
        blob.rename(backup)
        run("artifact", identifier, "--sha256", ref["sha256"], expected=1)
        p = run("run", *common, "--session", identifier, "--jsonl", expected=3)
        assert len(requests) == sent and json.loads(p.stdout.splitlines()[-1])["data"]["status"] == "needs_storage"
        if tmux:
            run("resume", identifier, "--detach")
            assert status(identifier)["state"] == "waiting_storage" and status(identifier)["live_verified"]
            backup.rename(blob)
            send(identifier, "/continue")
            eventually(lambda: len(requests) == sent+1)
            eventually(lambda: status(identifier)["state"] == "idle")
            run("stop", identifier)
        else:
            backup.rename(blob)
            run("run", *common, "--session", identifier, "--jsonl")
        assert db(identifier, "SELECT count(*) FROM effects")[0][0] == 2
        # Explicit orphan inventory/read/prune never touches registered data.
        orphan_bytes = b'{"output":"orphan for explicit operator inspection"}'
        orphan_hash = hashlib.sha256(orphan_bytes).hexdigest()
        orphan = blob.parent / orphan_hash
        orphan.write_bytes(orphan_bytes)
        orphan.chmod(0o400)
        inventory = json.loads(run("artifacts", identifier, "--unregistered", "--jsonl").stdout)
        assert inventory["unregistered"][0]["sha256"] == orphan_hash
        run("artifact", identifier, "--sha256", orphan_hash, expected=1)
        inspected = json.loads(run("artifact", identifier, "--sha256", orphan_hash, "--unregistered", "--jsonl").stdout)
        assert not inspected["registered"] and inspected["data"].encode() == orphan_bytes
        receipt = json.loads(run("artifacts", identifier, "--prune", "--jsonl").stdout)
        assert receipt["schema"] == 1 and receipt["session"] == identifier
        assert db(identifier, "SELECT count(*) FROM events WHERE kind='artifact.pruned'")[0][0] == 1
        assert receipt["removed_files"] == 1 and receipt["registered_removed"] == 0 and blob.read_bytes() == original
        # A published object whose reference commit fails is immediately
        # uncertain in both live and foreground ownership. Operator resolution
        # can bind that exact object, atomically preserving it from cleanup.
        if tmux:
            failed_id = json.loads(run("new", *common, "--prompt", "Reference commit fault", "--detach", "--jsonl").stdout)["id"]
            eventually(lambda: db(failed_id, "SELECT count(*) FROM effects WHERE state='outcome_unknown'")[0][0] == 1)
            eventually(lambda: status(failed_id)["state"] == "waiting_input")
            unknown = json.loads(db(failed_id, "SELECT data FROM events WHERE kind='tool.outcome_unknown' ORDER BY seq DESC LIMIT 1")[0][0])
        else:
            p = run("run", *common, "--prompt", "Reference commit fault", "--jsonl", expected=3)
            observed = [json.loads(line) for line in p.stdout.splitlines()]
            failed_id = observed[0]["session"]
            unknown = next(e["data"] for e in observed if e["type"] == "tool.outcome_unknown")
        assert unknown["phase"] == "result_commit" and unknown["outcome_unknown"]
        assert db(failed_id, "SELECT count(*) FROM artifact_refs")[0][0] == 0
        failed_journal = state / "sessions" / failed_id / "journal.sqlite"
        with sqlite3.connect(failed_journal) as connection:
            connection.execute("DROP TRIGGER fail_artifact_ref")
        operation = db(failed_id, "SELECT operation FROM effects")[0][0]
        report = {"schema": 1, "session": failed_id, "operation": operation, "decision": "observed",
                  "note": "Inspected the durably published captured read result.", "result": {"read_completed": True},
                  "artifact": dict(unknown["artifact"])}
        report_path = root / "report.json"
        report["artifact"]["bytes"] += 1
        report_path.write_text(json.dumps(report))
        run("reconcile", failed_id, "--report", str(report_path), expected=1)
        assert db(failed_id, "SELECT state FROM effects")[0][0] == "outcome_unknown"
        report["artifact"]["bytes"] -= 1
        report_path.write_text(json.dumps(report))
        run("reconcile", failed_id, "--report", str(report_path), "--jsonl")
        preserved = json.loads(run("artifact", failed_id, "--sha256", report["artifact"]["sha256"], "--limit", "64", "--jsonl").stdout)
        assert preserved["registered"] and db(failed_id, "SELECT count(*) FROM artifact_refs")[0][0] == 1
        if tmux:
            assert status(failed_id)["state"] == "idle"
            run("stop", failed_id)
        cleanup = json.loads(run("artifacts", failed_id, "--prune", "--jsonl").stdout)
        assert cleanup["removed_files"] == 0
        if not tmux:
            # Actual owned child completes, then its result file hits EFBIG.
            # The limit applies only to the agent fixture process, not the host.
            def ignore_file_size_signal():
                signal.signal(signal.SIGXFSZ, signal.SIG_IGN)
            child = subprocess.Popen([binary, "run", *common, "--prompt", "Durable command output", "--allow-command", "--jsonl", "--state-dir", str(state)],
                                     cwd=project, env=env, preexec_fn=ignore_file_size_signal,
                                     stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
            try:
                eventually(lambda: (project / "command.entered").exists())
                failure_id = next(row["id"] for line in run("sessions", "--jsonl").stdout.splitlines()
                                  if (row := json.loads(line))["id"] not in (identifier, failed_id))
                journal = state / "sessions" / failure_id / "journal.sqlite"
                # Schema growth must not make this artifact-only EFBIG fixture
                # fail on a final journal/state write as well. The encoded
                # artifact exceeds 128 KiB; the bounded journal has headroom.
                assert journal.stat().st_size <= 98304, journal.stat().st_size
                resource.prlimit(child.pid, resource.RLIMIT_FSIZE, (131072, 131072))
                (project / "command.release").touch()
                out, err = child.communicate(timeout=12)
                assert child.returncode == 3, (child.returncode, out[-6000:], err)
                observed = [json.loads(line) for line in out.splitlines()]
                unknown = next(e["data"] for e in observed if e["type"] == "tool.outcome_unknown")
                assert unknown["outcome_unknown"] and unknown["phase"] == "artifact_persistence" and "File too large" in unknown["error"]
                assert "AddressSanitizer" not in err and "runtime error:" not in err, err
                assert (project / "count.txt").read_text() == "one"
                assert db(failure_id, "SELECT state FROM effects")[0][0] == "outcome_unknown"
                assert db(failure_id, "SELECT count(*) FROM artifact_refs")[0][0] == 0
                sent = len(requests)
                run("run", *common, "--session", failure_id, "--allow-command", "--jsonl", expected=3)
                assert len(requests) == sent and (project / "count.txt").read_text() == "one"
                run("artifacts", failure_id, "--prune", expected=1)
            finally:
                (project / "command.release").touch()
                if child.poll() is None:
                    child.terminate()
                    child.communicate(timeout=5)
        assert not failures, failures
    finally:
        if tmux and socket_path.exists():
            subprocess.run([tmux, "-S", str(socket_path), "kill-server"], env=env, capture_output=True, timeout=5)
        server.shutdown()
        server.server_close()
        thread.join()

print("Artifact CLI/tmux passed: large result references, bounded retrieval, missing-data recovery, safe orphan cleanup and owned storage fault without replay (CPU).")
