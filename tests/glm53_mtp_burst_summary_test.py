#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify that MTP cost ranking preserves phase and failure accounting."""

import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile


spec = importlib.util.spec_from_file_location("mtp_summary", Path(sys.argv[1]))
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def row(**changes):
    record = {"event": "glm53_mtp_burst_timing", "position": 16384,
              "limit": 4, "drafted": 3, "accepted": 2, "emitted": 3,
              "stop": 0, "draft_begin_ns": 1, "draft_ns": 20,
              "verify_ns": 30, "match_ns": 2, "commit_ns": 3,
              "correction_ns": 10, "reconcile_ns": 4,
              "publish_ns": 5, "total_ns": 75}
    record.update(changes)
    return record


def raw(*records):
    return ("unrelated model log\n" + "\n".join(json.dumps(record)
            for record in records) + "\n").encode()


def rejects(payload):
    try:
        module.summarize(payload)
    except ValueError:
        return
    raise AssertionError("Malformed or absent MTP trace was accepted")


summary = module.summarize(raw(row(), row(accepted=1, emitted=2)))
assert summary["complete"] and summary["successful_bursts"] == 2
assert (summary["drafted"], summary["accepted"], summary["emitted"]) == (6, 3, 5)
assert summary["successful_burst_ns"] == 150
assert summary["stage_ranking"][0]["stage"] == "verify"
assert summary["stage_ranking"][0]["total_ns"] == 60
assert summary["stage_ranking"][0]["share_of_success_ns"] == 0.4
assert summary["emitted_per_successful_burst"] == 2.5

failure = {"event": "glm53_mtp_burst_failure", "position": 16387,
           "limit": 4, "stage": "correction", "status": 7, "elapsed_ns": 100}
incomplete = module.summarize(raw(row(), failure))
assert not incomplete["complete"] and incomplete["failed_bursts"] == 1
assert incomplete["failure_stages"] == {"correction": 1}
with tempfile.TemporaryDirectory(prefix="glm53-mtp-summary-") as directory:
    source = Path(directory) / "stderr.txt"
    output = Path(directory) / "summary.json"
    source.write_bytes(raw(row(), failure))
    command = subprocess.run([sys.executable, sys.argv[1], str(source),
                              "--output", str(output)], capture_output=True)
    assert command.returncode == 2
    assert json.loads(output.read_text())["failed_bursts"] == 1
rejects(raw())
rejects(raw(row(total_ns=74)))
rejects(raw(row(emitted=True)))
rejects(raw(row(accepted=4)))
env = os.environ.copy()
env["ASAN_OPTIONS"] = "detect_leaks=0"
env["UBSAN_OPTIONS"] = "halt_on_error=1"
env["LIE_GLM53_MTP_BURST_TRACE"] = "1"
fixture = subprocess.run([sys.argv[2]], env=env, capture_output=True,
                         check=True)
actual = module.summarize(fixture.stderr)
assert actual["complete"] and actual["successful_bursts"] == 4
assert (actual["drafted"], actual["accepted"], actual["emitted"]) == (8, 5, 8)
assert sum(stage["total_ns"] for stage in actual["stage_ranking"]) == actual["successful_burst_ns"]
print("MTP burst summary: phase ranking and failure accounting pass")
