#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Independent CPU-only review of one integrated GLM C1 and HTTP window."""

import hashlib
import json
from pathlib import Path
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def only(rows, event):
    found = [row for row in rows if row.get("event") == event]
    if len(found) != 1:
        raise ValueError(f"expected one {event} event, found {len(found)}")
    return found[0]


def main():
    stage = Path.cwd()
    evidence = stage / "evidence"
    findings = {"passed": False, "scope": "original-weight C1 and bounded Chat HTTP; no performance or task-quality gate"}
    try:
        plan = json.loads((evidence / "plan.json").read_text())
        assert plan["schema"] == "synapse-lie.glm53-phase-e-integrated.v1"
        hashes = {}
        for spec in list(plan["binaries"].values()) + list(plan["inputs"].values()):
            path = stage / spec["staged_path"]
            actual = digest(path)
            assert actual == spec["sha256"], str(path)
            hashes[str(path.relative_to(stage))] = actual
        bench_info = json.loads((evidence / "preflight-bench.stdout").read_text().splitlines()[-1])
        server_info = json.loads((evidence / "preflight-server.stdout").read_text().splitlines()[-1])
        assert bench_info["build_id"] == server_info["build_id"] == plan["build_id"]
        rows = [json.loads(line) for line in (evidence / "core-c1.jsonl").read_text().splitlines()]
        identity, input_row, job, complete = (only(rows, name) for name in
                                             ("identity", "input", "job", "complete"))
        assert identity["schema"] == "synapse-lie.core-bench.v1"
        assert identity["build_id"] == plan["build_id"] and identity["synthetic"] is False
        assert input_row["prompt_tokens"] == 16384
        assert input_row["physical_ids_sha256"] == plan["physical_ids_sha256"]
        assert job["prompt_tokens"] == 16384 and 0 < job["output_tokens"] <= 16
        assert len(job["output_ids"]) == job["output_tokens"]
        assert job["finish"] in ("stop", "length")
        assert complete["exit_code"] == 0
        http = json.loads((evidence / "http-response.json").read_text())
        assert http["status"] == 200 and http["server_returncode_before_stop"] is None
        assert http["response"]["model"] == "glm53-phase-e"
        assert len(http["response"]["choices"]) == 1
        assert http["response"]["choices"][0]["finish_reason"] in ("stop", "length")
        assert http["response"]["choices"][0]["message"]["role"] == "assistant"
        findings.update(passed=True, verified_staged_hashes=hashes,
                        shared_build_id=plan["build_id"], core_output_tokens=job["output_tokens"],
                        http_finish=http["response"]["choices"][0]["finish_reason"],
                        output_id_parity_assessed=False, quality_assessed=False)
    except (AssertionError, KeyError, ValueError, OSError, TypeError) as error:
        findings["error"] = repr(error)
    (evidence / "independent-review.json").write_text(json.dumps(findings, sort_keys=True, indent=2) + "\n")
    return 0 if findings["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
