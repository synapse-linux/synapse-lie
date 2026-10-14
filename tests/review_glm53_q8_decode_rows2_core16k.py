#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Review a phase-scoped original-Q8 K4096 two-row 16K comparison."""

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
    if receipt["cmake_option_delta"] != {"LIE_GLM53_Q8_DECODE_ROWS2": ["OFF", "ON"]}:
        raise ValueError("the build pair does not isolate Q8 two-row decode")
    if receipt["changed_shared_q8_isa"]:
        raise ValueError("the control Q8 device kernels changed")
    ids = read("physical-ids.json")
    if len(ids) != 16384:
        raise ValueError("physical prompt length changed")
    digest = hashlib.sha256(b"".join(struct.pack("<I", token) for token in ids)).hexdigest()
    if digest != plan["inputs"]["core16k"]["physical_ids_sha256"]:
        raise ValueError("physical prompt digest changed")
    order = ("control-a", "candidate-a", "candidate-b", "control-b")
    if tuple(command["tag"] for command in plan["commands"]) != order:
        raise ValueError("comparison order changed")
    samples = {}
    for tag in order:
        arm = "control" if tag.startswith("control") else "candidate"
        binary = Path("parent" if arm == "control" else "candidate") / "synapse-lie-bench"
        spec = plan["binaries"][arm]
        if hashlib.sha256(binary.read_bytes()).hexdigest() != spec["sha256"]:
            raise ValueError(f"{arm}: staged binary digest changed")
        preflight = read(evidence / f"preflight-{arm}.stdout")
        if preflight.get("build_id") != spec["build_id"] or preflight.get("mode") != "ar":
            raise ValueError(f"{arm}: build identity or mode changed")
        raw = (evidence / f"{tag}.jsonl").read_bytes()
        rows = [json.loads(line) for line in raw.splitlines()]
        if tuple(row.get("event") for row in rows) != (
                "identity", "core_ready", "input", "job", "sample", "complete"):
            raise ValueError(f"{tag}: incomplete core event sequence")
        identity, _, input_row, job, _, complete = rows
        expected = {"schema": "synapse-lie.core-bench.v1", "suite": "core", "mode": "ar",
                    "synthetic": False, "input_kind": "physical-tokens", "build_id": spec["build_id"],
                    "context_capacity": 16512, "prefill_chunk": 2048, "users": 1,
                    "output_limit": 128, "warmups": 0, "repetitions": 1,
                    "cache_policy": "off", "mtp_draft_tokens_requested": 0}
        if any(identity.get(key) != value for key, value in expected.items()):
            raise ValueError(f"{tag}: request geometry changed")
        if (input_row.get("physical_ids") != ids or input_row.get("physical_ids_sha256") != digest
                or job.get("prompt_tokens") != 16384 or job.get("prefill_tokens") != 16384
                or job.get("prefill_calls") != 8 or job.get("cached_tokens") != 0
                or complete.get("exit_code") != 0):
            raise ValueError(f"{tag}: input or completion changed")
        result = read(evidence / f"{tag}.result.json")
        if result.get("exit_code") != 0 or result.get("guard_error") is not None:
            raise ValueError(f"{tag}: command failed")
        emitted, calls, finish = (job.get(key) for key in
                                  ("output_tokens", "decode_calls", "finish"))
        if (type(emitted) is not int or not 1 <= emitted <= 128
                or finish not in ("length", "stop")
                or calls != emitted + (finish == "stop")
                or (finish == "length" and emitted != 128)):
            raise ValueError(f"{tag}: incomplete decode")
        pp_ns, tg_ns = job.get("prefill_ns"), job.get("decode_ns")
        if type(pp_ns) is not int or pp_ns <= 0 or type(tg_ns) is not int or tg_ns <= 0:
            raise ValueError(f"{tag}: phase timer missing")
        samples[tag] = {"arm": arm, "prefill_ns": pp_ns, "decode_ns": tg_ns,
                        "prefill_tps": 16384e9 / pp_ns,
                        "decode_tps": emitted * 1e9 / tg_ns,
                        "output_tokens": emitted, "decode_calls": calls, "finish": finish,
                        "bench_sha256": hashlib.sha256(raw).hexdigest()}
    aggregate = {}
    for arm in ("control", "candidate"):
        pair = [sample for sample in samples.values() if sample["arm"] == arm]
        aggregate[arm] = {"prefill_tps": 32768e9 / sum(s["prefill_ns"] for s in pair),
                          "decode_tps": (sum(s["output_tokens"] for s in pair) * 1e9 /
                                         sum(s["decode_ns"] for s in pair)),
                          "prefill_median_tps": statistics.median(s["prefill_tps"] for s in pair)}
    decode_comparable = len({(s["output_tokens"], s["finish"]) for s in samples.values()}) == 1
    result = {"SPDX-License-Identifier": "MIT",
              "schema": "synapse-lie.glm53-q8-decode-rows2-core16k-review.v1",
              "passed": True, "quality_gate_used": False,
              "physical_ids_sha256": digest, "sample_order": list(order),
              "samples": samples, "aggregate": aggregate,
              "decode_comparison_valid": decode_comparable,
              "candidate_delta_percent": {
                  "prefill_percent": (aggregate["candidate"]["prefill_tps"] /
                                      aggregate["control"]["prefill_tps"] - 1) * 100,
                  "decode_percent": ((aggregate["candidate"]["decode_tps"] /
                                      aggregate["control"]["decode_tps"] - 1) * 100
                                     if decode_comparable else None)},
              "interpretation": plan["review_interpretation"]}
    with (evidence / "independent-review.json").open("x") as output:
        json.dump(result, output, indent=2, sort_keys=True)
        output.write("\n")


if __name__ == "__main__":
    main()
