# SPDX-License-Identifier: MIT
"""Artifact read through the actual direct C adapter/host; synthetic executor."""
import hashlib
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
with tempfile.TemporaryDirectory(prefix="lie-agent-artifact-native-") as directory:
    root = Path(directory)
    project, state = root / "project", root / "state"
    project.mkdir()
    content = "NATIVE-CPU-FIXTURE café 🙂\n" + "x"*24000
    (project / "fixture.txt").write_text(content)
    (project / "AGENTS.md").write_text("Keep native artifacts bound to this session.\n")
    common = ["--backend", "native", "--model", "fixture", "--model-path", ":fixture:",
              "--context", "8192", "--chunk", "2", "--max-tokens", "512", "--jsonl"]

    def run(*args):
        p = subprocess.run([binary, "run", *common, *args, "--state-dir", str(state)], cwd=project,
                           env=environment, capture_output=True, text=True, timeout=20)
        assert p.returncode == 0, (args, p.returncode, p.stdout[-6000:], p.stderr)
        assert "AddressSanitizer" not in p.stderr and "runtime error:" not in p.stderr, p.stderr
        return [json.loads(line) for line in p.stdout.splitlines()]

    events = run("--prompt", "AGENT-NATIVE-ARTIFACT")
    identifier = events[0]["session"]
    results = [e["data"] for e in events if e["type"] == "tool.finished"]
    assert len(results) == 2 and results[0]["external_result"] and results[1]["registered"]
    assert "NATIVE-CPU-FIXTURE" in results[1]["data"]
    assert events[-1]["type"] == "native.retirement" and events[-1]["data"]["model_retired"]
    assert events[-1]["data"]["operations"] == 3 and events[-1]["data"]["synthetic"]
    ref = results[0]["artifact"]
    payload = (state / "sessions" / identifier / "artifacts" / ref["sha256"]).read_bytes()
    assert hashlib.sha256(payload).hexdigest() == ref["sha256"] and json.loads(payload)["content"] == content
    with sqlite3.connect(state / "sessions" / identifier / "journal.sqlite") as db:
        assert db.execute("SELECT count(*) FROM artifact_refs").fetchone()[0] == 1
        assert db.execute("SELECT count(*) FROM effects WHERE state='completed'").fetchone()[0] == 2
    recovered = run("--session", identifier)
    assert not any(e["type"] == "tool.started" for e in recovered)
    assert recovered[-1]["data"]["operations"] == 1

print("Native artifact loop and model retirement passed on the existing C core with a synthetic CPU executor; NOT-INFERENCE.")
