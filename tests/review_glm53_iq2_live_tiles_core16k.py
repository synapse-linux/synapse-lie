#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Review the original-IQ2 live-tile specialization ABBA performance screen."""

import hashlib
import json
from pathlib import Path
import statistics
import struct


def read(path):
    return json.loads(Path(path).read_text())


def main():
    evidence = Path("evidence")
    plan = read(evidence / "plan.json")
    receipt = read(plan["build_pair_config"])
    assert receipt["schema"] == "synapse-lie.glm53-iq2-live-codegen.v1"
    assert receipt["cmake_option_delta"] == {"LIE_GLM53_IQ2_LIVE_TILES": ["OFF", "ON"]}
    assert receipt["existing_routed_device_functions_unchanged"] == 17
    assert receipt["baseline_kernel"]["resources"]["vgpr_count"] == 143
    assert receipt["live_kernel"]["resources"]["vgpr_count"] == 256
    assert receipt["live_kernel"]["resources"]["vgpr_spill_count"] == 0

    ids = read("physical-ids.json")
    assert len(ids) == 16384
    digest = hashlib.sha256(b"".join(struct.pack("<I", value) for value in ids)).hexdigest()
    assert digest == plan["inputs"]["core16k"]["physical_ids_sha256"]

    expected = ("control-a", "candidate-a", "candidate-b", "control-b")
    assert tuple(row["tag"] for row in plan["commands"]) == expected
    arms = {"control-a": "control", "candidate-a": "candidate",
            "candidate-b": "candidate", "control-b": "control"}
    samples = {}
    for tag in expected:
        arm = arms[tag]
        spec = plan["binaries"][arm]
        binary = Path("parent" if arm == "control" else "candidate") / "synapse-lie-bench"
        assert hashlib.sha256(binary.read_bytes()).hexdigest() == spec["sha256"]
        assert receipt[f"{arm}_bench_sha256"] == spec["sha256"]
        assert receipt[f"{arm}_build_id"] == spec["build_id"]
        preflight = read(evidence / f"preflight-{arm}.stdout")
        assert preflight["build_id"] == spec["build_id"] and preflight["mode"] == "ar"
        assert "MTP" in preflight["unsupported"]

        raw = (evidence / f"{tag}.jsonl").read_bytes()
        rows = [json.loads(line) for line in raw.splitlines()]
        assert tuple(row.get("event") for row in rows) == (
            "identity", "core_ready", "input", "job", "sample", "complete")
        identity, _, input_row, job, _, complete = rows
        assert identity["schema"] == "synapse-lie.core-bench.v1"
        assert identity["suite"] == "core" and identity["mode"] == "ar"
        assert identity["synthetic"] is False and identity["build_id"] == spec["build_id"]
        assert identity["input_kind"] == "physical-tokens"
        assert identity["context_capacity"] == 16512 and identity["prefill_chunk"] == 2048
        assert identity["users"] == 1 and identity["output_limit"] == 128
        assert identity["warmups"] == 0 and identity["repetitions"] == 1
        assert identity["cache_policy"] == "off" and identity["mtp_draft_tokens_requested"] == 0
        assert input_row["physical_ids"] == ids and input_row["physical_ids_sha256"] == digest
        assert job["prompt_tokens"] == 16384 and job["prefill_tokens"] == 16384
        assert job["prefill_calls"] == 8 and job["cached_tokens"] == 0
        assert complete["exit_code"] == 0
        result = read(evidence / f"{tag}.result.json")
        assert result["exit_code"] == 0 and result["guard_error"] is None
        emitted, calls, finish = (job[key] for key in
                                  ("output_tokens", "decode_calls", "finish"))
        assert type(emitted) is int and 1 <= emitted <= 128
        assert finish in ("length", "stop") and calls == emitted + (finish == "stop")
        if finish == "length":
            assert emitted == 128
        pp_ns, tg_ns = job["prefill_ns"], job["decode_ns"]
        assert type(pp_ns) is int and pp_ns > 0 and type(tg_ns) is int and tg_ns > 0
        samples[tag] = {"arm": arm, "prefill_ns": pp_ns, "decode_ns": tg_ns,
                        "prefill_tps": 16384e9 / pp_ns,
                        "decode_tps": emitted * 1e9 / tg_ns,
                        "output_tokens": emitted, "decode_calls": calls,
                        "finish": finish, "bench_sha256": hashlib.sha256(raw).hexdigest()}

    aggregate = {}
    for arm in ("control", "candidate"):
        rows = [samples[tag] for tag in expected if samples[tag]["arm"] == arm]
        aggregate[arm] = {
            "prefill_tps": 32768e9 / sum(row["prefill_ns"] for row in rows),
            "decode_tps": sum(row["output_tokens"] for row in rows) * 1e9 /
                          sum(row["decode_ns"] for row in rows),
            "prefill_per_request_median_tps": statistics.median(row["prefill_tps"] for row in rows),
            "decode_per_request_median_tps": statistics.median(row["decode_tps"] for row in rows),
        }
    decode_comparable = len({(row["output_tokens"], row["finish"])
                             for row in samples.values()}) == 1
    output = {
        "SPDX-License-Identifier": "MIT",
        "schema": "synapse-lie.glm53-iq2-live-tiles-core16k-review.v1",
        "passed": True, "quality_gate_used": False,
        "physical_ids_sha256": digest, "sample_order": list(expected),
        "decode_comparison_valid": decode_comparable,
        "samples": samples, "aggregate": aggregate,
        "candidate_delta_percent": {
            "prefill_percent": (aggregate["candidate"]["prefill_tps"] /
                                aggregate["control"]["prefill_tps"] - 1) * 100,
            "decode_percent": ((aggregate["candidate"]["decode_tps"] /
                                aggregate["control"]["decode_tps"] - 1) * 100
                               if decode_comparable else None),
        },
        "interpretation": plan["review_interpretation"],
    }
    with (evidence / "independent-review.json").open("x") as stream:
        json.dump(output, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
