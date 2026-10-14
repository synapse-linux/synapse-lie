#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Review the original-Q8 BK4 sixteen-wave prefill ABBA screen."""

import hashlib
import json
from pathlib import Path
import statistics
import struct


def read_json(path):
    return json.loads(Path(path).read_text())


def main():
    evidence = Path("evidence")
    plan = read_json(evidence / "plan.json")
    ids = read_json("physical-ids.json")
    receipt = read_json(plan["build_pair_config"])
    if receipt["option_delta"] != {"LIE_GLM53_Q8_BK4_WAVE16": ["OFF", "ON"]}:
        raise ValueError("build receipt does not isolate the planned Q8 tile switch")
    isolation = receipt["function_isolation"]
    if (isolation["common_function_bodies_identical"] != 10 or
            isolation["changed_common_function_bodies"] != 0 or
            isolation["removed_exact_bk4_eight_wave_variants"] != 2 or
            isolation["added_exact_bk4_sixteen_wave_variants"] != 2 or
            isolation["max_flat_workgroup_size"] != {
                "control": {"f32_output": 256, "half_output": 256},
                "candidate": {"f32_output": 512, "half_output": 512}}):
        raise ValueError("saved Q8 device functions are not isolated to BK4")
    for output in ("f32_output", "half_output"):
        pair = receipt["kernels"][output]
        if pair["control"]["kernel"]["function_sha256"] == pair["candidate"]["kernel"]["function_sha256"]:
            raise ValueError(f"{output}: original-Q8 device body did not change")
        for arm in ("control", "candidate"):
            resources = pair[arm]["kernel"]["resources"]
            if (resources["vgpr_spill_count"] or resources["sgpr_spill_count"] or
                    resources["private_segment_fixed_size"]):
                raise ValueError(f"{output}/{arm}: Q8 kernel spills in saved codegen")
    for arm in ("control", "candidate"):
        binary = Path("parent" if arm == "control" else "candidate") / "synapse-lie-bench"
        saved = receipt["executables"][arm]
        spec = plan["binaries"][arm]
        if (hashlib.sha256(binary.read_bytes()).hexdigest() != spec["sha256"] or
                saved["sha256"] != spec["sha256"] or
                saved["build_id"] != spec["build_id"]):
            raise ValueError(f"{arm}: staged executable differs from frozen binary")
    if len(ids) != 16384:
        raise ValueError("physical token count differs from the frozen plan")
    digest = hashlib.sha256(b"".join(struct.pack("<I", value) for value in ids)).hexdigest()
    if digest != plan["inputs"]["core16k"]["physical_ids_sha256"]:
        raise ValueError("physical token digest differs from the frozen plan")
    expected = ("control-a", "candidate-a", "candidate-b", "control-b")
    if tuple(row["tag"] for row in plan["commands"]) != expected:
        raise ValueError("commands are not in frozen ABBA order")

    samples = {}
    arms = {"control-a": "control", "candidate-a": "candidate",
            "candidate-b": "candidate", "control-b": "control"}
    for tag in expected:
        arm = arms[tag]
        spec = plan["binaries"][arm]
        preflight = read_json(evidence / f"preflight-{arm}.stdout")
        if (preflight.get("build_id") != spec["build_id"] or
                preflight.get("mode") != "ar" or
                "MTP" not in preflight.get("unsupported", "")):
            raise ValueError(f"{arm}: binary identity or AR/no-MTP mode mismatch")

        raw = (evidence / f"{tag}.jsonl").read_bytes()
        rows = [json.loads(line) for line in raw.splitlines()]
        if tuple(row.get("event") for row in rows) != (
                "identity", "core_ready", "input", "job", "sample", "complete"):
            raise ValueError(f"{tag}: incomplete core event sequence")
        identity, _, input_row, job, _, complete = rows
        if (identity.get("schema") != "synapse-lie.core-bench.v1" or
                identity.get("suite") != "core" or identity.get("mode") != "ar" or
                identity.get("synthetic") is not False or
                identity.get("input_kind") != "physical-tokens" or
                identity.get("build_id") != spec["build_id"] or
                identity.get("context_capacity") != 16512 or
                identity.get("prefill_chunk") != 2048 or identity.get("users") != 1 or
                identity.get("output_limit") != 128 or identity.get("warmups") != 0 or
                identity.get("repetitions") != 1 or identity.get("cache_policy") != "off" or
                identity.get("mtp_draft_tokens_requested") != 0):
            raise ValueError(f"{tag}: benchmark geometry or mode differs")
        if (input_row.get("physical_ids") != ids or
                input_row.get("physical_ids_sha256") != digest or
                job.get("prompt_tokens") != 16384 or job.get("prefill_tokens") != 16384 or
                job.get("prefill_calls") != 8 or job.get("cached_tokens") != 0 or
                complete.get("exit_code") != 0):
            raise ValueError(f"{tag}: physical prompt, cache state or completion mismatch")

        emitted, calls, finish = (job.get(key) for key in
                                  ("output_tokens", "decode_calls", "finish"))
        if (type(emitted) is not int or not 1 <= emitted <= 128 or
                finish not in ("length", "stop") or
                calls != emitted + (finish == "stop") or
                (finish == "length" and emitted != 128)):
            raise ValueError(f"{tag}: malformed decode completion")
        command = read_json(evidence / f"{tag}.result.json")
        if command.get("exit_code") != 0 or command.get("guard_error") is not None:
            raise ValueError(f"{tag}: request command failed")
        pp_ns, tg_ns = job.get("prefill_ns"), job.get("decode_ns")
        if type(pp_ns) is not int or pp_ns <= 0 or type(tg_ns) is not int or tg_ns <= 0:
            raise ValueError(f"{tag}: missing phase timer")
        samples[tag] = {
            "arm": arm, "prefill_ns": pp_ns, "decode_ns": tg_ns,
            "prefill_tps": 16384e9 / pp_ns,
            "decode_tps": emitted * 1e9 / tg_ns,
            "output_tokens": emitted, "decode_calls": calls, "finish": finish,
            "first_token_ns": job.get("first_token_ns"),
            "total_ns": job.get("total_ns"),
            "bench_sha256": hashlib.sha256(raw).hexdigest(),
        }

    aggregate = {}
    for arm in ("control", "candidate"):
        rows = [samples[tag] for tag in expected if samples[tag]["arm"] == arm]
        aggregate[arm] = {
            "prefill_tps": 32768e9 / sum(row["prefill_ns"] for row in rows),
            "decode_tps": (sum(row["output_tokens"] for row in rows) * 1e9 /
                           sum(row["decode_ns"] for row in rows)),
            "prefill_per_request_median_tps": statistics.median(
                row["prefill_tps"] for row in rows),
            "decode_per_request_median_tps": statistics.median(
                row["decode_tps"] for row in rows),
        }
    decode_comparable = len({(row["output_tokens"], row["finish"])
                             for row in samples.values()}) == 1
    out = {
        "SPDX-License-Identifier": "MIT",
        "schema": "synapse-lie.glm53-q8-bk4-wave16-core16k-review.v1",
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
        json.dump(out, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
