# SPDX-License-Identifier: MIT
"""Same C compactor/host and existing core, synthetic executor; NOT-INFERENCE."""
import json
import os
from pathlib import Path
import sqlite3
import subprocess
import sys
import tempfile

binary = str(Path(sys.argv[1]).resolve())
environment = dict(os.environ, GIT_CONFIG_GLOBAL="/dev/null", GIT_CONFIG_NOSYSTEM="1")
for key in ("LIE_AGENT_BACKEND", "LIE_AGENT_MODEL_PATH", "LIE_AGENT_FIXTURE_RETAIN_MODEL_CLOSE", "LIE_AGENT_FIXTURE_PREFILL_GATE"):
    environment.pop(key, None)
with tempfile.TemporaryDirectory(prefix="lie-agent-compact-native-") as directory:
    root = Path(directory)
    project, state = root / "project", root / "state"
    project.mkdir()
    (project / "AGENTS.md").write_text("Native summary source must preserve original outcomes.\n")
    (project / "fixture.txt").write_text("NATIVE-CPU-FIXTURE\n")
    common = ["--backend", "native", "--model", "fixture", "--model-path", ":fixture:",
              "--context", "8192", "--chunk", "2", "--max-tokens", "256", "--max-turns", "128", "--jsonl"]

    def run(*args):
        result = subprocess.run([binary, "run", *common, *args, "--state-dir", str(state)], cwd=project,
                                env=environment, capture_output=True, text=True, timeout=25)
        assert result.returncode == 0, (args, result.returncode, result.stdout[-4000:], result.stderr)
        assert "AddressSanitizer" not in result.stderr and "runtime error:" not in result.stderr, result.stderr
        return [json.loads(line) for line in result.stdout.splitlines()]

    first = run("--prompt", "AGENT-NATIVE-SCRIPT")
    identifier = first[0]["session"]
    journal = state / "sessions" / identifier / "journal.sqlite"
    with sqlite3.connect(journal) as db:
        assert db.execute("SELECT count(*) FROM effects").fetchone()[0] == 1
        for i in range(6):
            for role in ("user", "assistant"):
                db.execute("INSERT INTO events(at_ms,kind,run,data) VALUES(0,'message',NULL,?)",
                           (json.dumps({"role": role, "content": "Historical source "+"x"*8000}),))
        for role, content in (("user", "AGENT-NATIVE-SCRIPT"), ("assistant", "Continuation ready.")):
            db.execute("INSERT INTO events(at_ms,kind,run,data) VALUES(0,'message',NULL,?)", (json.dumps({"role": role, "content": content}),))
        original = db.execute("SELECT seq,data FROM events WHERE kind='message' ORDER BY seq").fetchall()
    # The injected fixture history bypasses the managed writer; adopt its pages.
    adopted = subprocess.run([binary, "storage", "--adopt", "--state-dir", str(state)], cwd=project,
                             env=environment, capture_output=True, text=True, timeout=10)
    assert adopted.returncode == 0, adopted.stderr
    events = run("--session", identifier, "--auto-compact")
    assert any(e["type"] == "context.compaction.finished" for e in events)
    budgets = [e["data"] for e in events if e["type"] == "context.budget"]
    assert any(b["purpose"] == "compaction" for b in budgets) and budgets[-1]["purpose"] == "agent"
    assert all(e["data"]["job_retired"] for e in events if e["type"] == "backend.closed")
    final = events[-1]["data"]
    assert events[-1]["type"] == "native.retirement" and final["model_retired"] and not final["lease_held"]
    assert final["operations"] == len(budgets) and final["synthetic"]
    with sqlite3.connect(journal) as db:
        assert db.execute("SELECT seq,data FROM events WHERE kind='message' ORDER BY seq").fetchall()[:len(original)] == original
        assert db.execute("SELECT count(*) FROM effects").fetchone()[0] == 1
        projection = json.loads(db.execute("SELECT value FROM metadata WHERE key='context_projection'").fetchone()[0])
        assert "Synthetic summary" in projection["summary"]
    # New host reconstructs the committed projection without replaying read_file.
    recovered = run("--session", identifier)
    assert not any(e["type"] == "context.compaction.started" for e in recovered)
    assert recovered[-1]["data"]["operations"] == 1

print("Direct compaction passed with existing core and real host retirement; synthetic CPU only, no inference/fit claim.")
