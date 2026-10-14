#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Independently audit the four frozen core-bench measurements; no quality verdict."""

import hashlib
import json
from pathlib import Path
import struct
import sys


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def review(stage):
    evidence = stage / "evidence"
    plan = json.loads((evidence / "plan.json").read_text())
    collection = json.loads((evidence / "run-collection.json").read_text())
    for name, expected in collection["artifacts"].items():
        assert digest(stage / name) == expected, (name, "collection hash")
    measurements = []
    for command in plan["commands"]:
        tag = command["tag"]
        result = json.loads((evidence / f"{tag}.result.json").read_text())
        assert result["exit_code"] == 0 and result["guard_error"] is None
        assert result["command"] == [str(stage / x) if x.startswith(("parent/", "candidate/")) else x
                                     for x in command["argv"]]
        binary = plan["binaries"][command["arm"]]
        assert digest(stage / binary["staged_path"]) == binary["sha256"]
        spec = plan["inputs"][command["input"]]
        input_path = stage / spec["staged_path"]
        assert digest(input_path) == spec["sha256"]
        expected_ids = json.loads(input_path.read_text())
        rows = [json.loads(line) for line in (evidence / f"{tag}.bench.jsonl").read_text().splitlines()]
        assert [r["event"] for r in rows] == ["identity", "core_ready", "input", "job", "sample", "complete"]
        identity, ready, physical, job, sample, complete = rows
        assert identity["suite"] == "core" and identity["synthetic"] is False
        assert identity["execution"] == "shared-reactive-core" and identity["mode"] == "ar"
        assert identity["users"] == 1 and identity["output_limit"] == 128
        assert identity["warmups"] == 0 and identity["repetitions"] == 1
        assert identity["prefill_chunk"] == 2048 and identity["context_capacity"] == spec["context_capacity"]
        assert identity["cache_policy"] == "off" and identity["prefix_cache_bytes"] == 0
        assert identity["input_kind"] == "physical-tokens"
        assert physical["physical_ids"] == expected_ids
        ids_hash = hashlib.sha256(b"".join(struct.pack("<I", v) for v in expected_ids)).hexdigest()
        assert physical["physical_ids_sha256"] == ids_hash == spec["physical_ids_sha256"]
        count = spec["physical_prompt_tokens"]
        assert len(expected_ids) == physical["prompt_tokens"] == job["prompt_tokens"] == job["prefill_tokens"] == count
        assert job["prefill_calls"] == count // 2048
        assert job["output_tokens"] == len(job["output_ids"]) == job["decode_calls"] == 128
        assert job["finish"] == "length" and job["warmup"] == job["rep"] == job["user"] == 0
        assert all(isinstance(v, int) and 0 <= v < 2**32 for v in job["output_ids"])
        assert all(job[k] == 0 for k in ("cached_tokens", "cache_capture_ns", "cache_restore_ns", "ssd_cached_tokens",
                                         "ssd_read_ns", "mtp_drafted_tokens", "mtp_accepted_tokens"))
        assert all(job[k] > 0 for k in ("prefill_ns", "decode_ns", "total_ns", "first_token_ns"))
        assert job["total_ns"] >= job["first_token_ns"] >= job["prefill_ns"]
        assert sample["output_tokens"] == sample["decode_single_calls"] == 128
        assert sample["cache_hits"] == sample["cache_captures"] == sample["cache_budget_bytes"] == 0
        assert complete["exit_code"] == 0
        measurements.append({"tag": tag, "arm": command["arm"], "input": command["input"],
                             "binary_sha256": binary["sha256"], "input_sha256": spec["sha256"],
                             "physical_ids_sha256": ids_hash, "job": job,
                             "load_to_ready_ns": ready["load_to_ready_ns"],
                             "pp_tps": count * 1e9 / job["prefill_ns"],
                             "tg_tps": 128 * 1e9 / job["decode_ns"],
                             "bench_sha256": digest(evidence / f"{tag}.bench.jsonl")})
    assert [(x["arm"], x["input"]) for x in measurements] == [
        ("parent", "16k"), ("candidate", "16k"), ("parent", "128k"), ("candidate", "128k")]
    report = {"schema": "synapse-lie.glm53-matrix-iq2-157-review.v1", "passed": True,
              "verified_artifacts": len(collection["artifacts"]), "measurements": measurements,
              "task_quality_assessed": False, "statistical_qualification": False,
              "sequence_equality_required": False,
              "scope": "Canonical execution, input identity, original-model PP/TG timing and hashes only."}
    with (evidence / "independent-review.json").open("x") as stream:
        json.dump(report, stream, indent=2, sort_keys=True)
        stream.write("\n")
    print(json.dumps({"passed": True, "commands": len(measurements)}))


if __name__ == "__main__":
    review(Path(sys.argv[1]) if len(sys.argv) == 2 else Path.cwd())
