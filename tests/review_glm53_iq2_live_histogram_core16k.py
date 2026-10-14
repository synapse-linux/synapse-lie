#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Review one original-model IQ2 live-tile diagnostic, without timing claims."""

import hashlib
import json
from pathlib import Path
import struct


def main():
    evidence = Path("evidence")
    plan = json.loads((evidence / "plan.json").read_text())
    ids = json.loads(Path("physical-ids.json").read_text())
    assert len(ids) == 16384
    digest = hashlib.sha256(b"".join(struct.pack("<I", value) for value in ids)).hexdigest()
    assert digest == plan["inputs"]["core16k"]["physical_ids_sha256"]

    binary = Path("candidate/synapse-lie-bench")
    spec = plan["binaries"]["candidate"]
    assert hashlib.sha256(binary.read_bytes()).hexdigest() == spec["sha256"]
    preflight = json.loads((evidence / "preflight-candidate.stdout").read_text())
    assert preflight["build_id"] == spec["build_id"] and preflight["mode"] == "ar"
    assert "MTP" in preflight["unsupported"]

    rows = [json.loads(line) for line in (evidence / "histogram.jsonl").read_text().splitlines()]
    assert tuple(row.get("event") for row in rows) == (
        "identity", "core_ready", "input", "job", "sample", "complete")
    identity, _, input_row, job, _, complete = rows
    assert identity["schema"] == "synapse-lie.core-bench.v1"
    assert identity["suite"] == "core" and identity["mode"] == "ar"
    assert identity["build_id"] == spec["build_id"] and identity["synthetic"] is False
    assert identity["context_capacity"] == 16512 and identity["prefill_chunk"] == 2048
    assert identity["users"] == 1 and identity["output_limit"] == 1
    assert identity["warmups"] == 0 and identity["repetitions"] == 1
    assert identity["cache_policy"] == "off" and identity["mtp_draft_tokens_requested"] == 0
    assert input_row["physical_ids"] == ids and input_row["physical_ids_sha256"] == digest
    assert job["prompt_tokens"] == 16384 and job["prefill_tokens"] == 16384
    assert job["prefill_calls"] == 8 and job["cached_tokens"] == 0
    assert complete["exit_code"] == 0
    result = json.loads((evidence / "histogram.result.json").read_text())
    assert result["exit_code"] == 0 and result["guard_error"] is None

    raw = (evidence / "histogram.stderr").read_bytes()
    calls = 0
    buckets = [0] * 9
    for number, line in enumerate(raw.splitlines(), 1):
        if b'"event":"glm53_iq2_live_histogram"' not in line:
            continue
        row = json.loads(line)
        hist = row["live_tiles"]
        assert row["event"] == "glm53_iq2_live_histogram", number
        assert row["pair_tile"] == 128 and 1 <= row["tokens"] <= 2048, number
        assert row["experts"] == 288 and len(hist) == 9, number
        assert all(type(value) is int and value >= 0 for value in hist), number
        assert row["tasks"] == sum(hist[1:]), number
        assert hist[0] <= row["experts"], number
        calls += 1
        buckets = [a + b for a, b in zip(buckets, hist)]
    assert calls > 0 and sum(buckets[1:]) > 0
    tasks = sum(buckets[1:])
    output = {
        "SPDX-License-Identifier": "MIT",
        "schema": "synapse-lie.glm53-iq2-live-histogram-review.v1",
        "passed": True,
        "performance_claim": False,
        "physical_ids_sha256": digest,
        "stderr_sha256": hashlib.sha256(raw).hexdigest(),
        "calls": calls,
        "tasks": tasks,
        "empty_expert_buckets": buckets[0],
        "live_tiles": buckets,
        "kyojin_6_7_8_tasks": sum(buckets[6:9]),
        "kyojin_6_7_8_task_fraction": sum(buckets[6:9]) / tasks,
        "interpretation": "Observed original-IQ2 task geometry only; histogram synchronization invalidates timing.",
    }
    with (evidence / "independent-review.json").open("x") as stream:
        json.dump(output, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
