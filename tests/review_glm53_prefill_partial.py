#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Review prefill from completed C1 requests with unequal decode lengths."""

import argparse
import hashlib
import json
from pathlib import Path
import struct


def digest(data):
    return hashlib.sha256(data).hexdigest()


def load_rows(path):
    raw = path.read_bytes()
    return [json.loads(line) for line in raw.splitlines()], digest(raw)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--plan", type=Path, required=True)
    parser.add_argument("--evidence", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    plan = json.loads(args.plan.read_text())
    evidence = args.evidence
    original_review = json.loads((evidence / "review.result.json").read_text())
    assert original_review["exit_code"] == 1
    ids_path = Path(plan["inputs"]["core16k"]["path"])
    ids_data = ids_path.read_bytes()
    assert digest(ids_data) == plan["inputs"]["core16k"]["sha256"]
    ids = json.loads(ids_data)
    assert len(ids) == 16384
    ids_digest = digest(b"".join(struct.pack("<I", value) for value in ids))
    order = ("candidate-a", "control-a", "control-b", "candidate-b")
    assert tuple(command["tag"] for command in plan["commands"]) == order
    samples = {}
    for tag in order:
        arm = "candidate" if tag.startswith("candidate") else "control"
        spec = plan["binaries"][arm]
        preflight = json.loads((evidence / f"preflight-{arm}.stdout").read_text())
        assert preflight["build_id"] == spec["build_id"], tag
        result = json.loads((evidence / f"{tag}.result.json").read_text())
        assert result["exit_code"] == 0 and result["guard_error"] is None, tag
        rows, raw_sha = load_rows(evidence / f"{tag}.jsonl")
        assert tuple(row.get("event") for row in rows) == (
            "identity", "core_ready", "input", "job", "sample", "complete"
        ), tag
        identity, _, input_row, job, _, complete = rows
        for key, expected in {
            "schema": "synapse-lie.core-bench.v1", "suite": "core", "mode": "ar",
            "synthetic": False, "input_kind": "physical-tokens",
            "build_id": spec["build_id"], "context_capacity": 16512,
            "prefill_chunk": 2048, "users": 1, "output_limit": 128,
            "warmups": 0, "repetitions": 1, "cache_policy": "off",
            "mtp_draft_tokens_requested": 0,
        }.items():
            assert identity.get(key) == expected, (tag, key)
        assert input_row["physical_ids"] == ids, tag
        assert input_row["physical_ids_sha256"] == ids_digest, tag
        assert job["prompt_tokens"] == job["prefill_tokens"] == 16384, tag
        assert job["prefill_calls"] == 8 and job["cached_tokens"] == 0, tag
        assert 1 <= job["output_tokens"] <= 128, tag
        assert job["finish"] in ("length", "stop"), tag
        expected_calls = job["output_tokens"] + (job["finish"] == "stop")
        assert job["decode_calls"] == expected_calls, tag
        assert complete["exit_code"] == 0, tag
        ns = job["prefill_ns"]
        assert type(ns) is int and ns > 0, tag
        samples[tag] = {
            "prefill_ns": ns, "prefill_tps": 16384e9 / ns,
            "output_tokens": job["output_tokens"], "decode_calls": job["decode_calls"],
            "finish": job["finish"],
            "bench_sha256": raw_sha,
        }
    aggregate = {
        arm: 32768e9 / sum(samples[f"{arm}-{suffix}"]["prefill_ns"]
                             for suffix in ("a", "b"))
        for arm in ("candidate", "control")
    }
    report = {
        "SPDX-License-Identifier": "MIT",
        "schema": "synapse-lie.glm53-prefill-partial-review.v1",
        "original_review_exit_code": original_review["exit_code"],
        "review_scope": "prefill only; decode lengths differ",
        "plan_sha256": digest(args.plan.read_bytes()),
        "physical_ids_sha256": ids_digest,
        "samples": samples,
        "aggregate_prefill_tps": aggregate,
        "candidate_prefill_delta_percent":
            (aggregate["candidate"] / aggregate["control"] - 1) * 100,
        "decode_comparison_valid": False,
        "quality_gate_used": False,
    }
    with args.output.open("x") as out:
        json.dump(report, out, indent=2, sort_keys=True)
        out.write("\n")


if __name__ == "__main__":
    main()
