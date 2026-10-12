#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Review the isolated GLM KDA block inverse 16K prefill increment without a quality gate."""
import hashlib
import json
from pathlib import Path
import struct


def main():
    evidence = Path("evidence")
    plan = json.loads((evidence / "plan.json").read_text())
    ids = json.loads(Path("physical-ids.json").read_text())
    if len(ids) != 16384:
        raise ValueError("physical token count differs from frozen plan")
    digest = hashlib.sha256(b"".join(struct.pack("<I", value) for value in ids)).hexdigest()
    expected_order = ("candidate-a", "control-a", "control-b", "candidate-b")
    if tuple(row["tag"] for row in plan["commands"]) != expected_order:
        raise ValueError("window order differs from the frozen 16K comparison")
    samples = {}
    for tag, arm in (("candidate-a", "candidate"), ("control-a", "control"),
                     ("control-b", "control"), ("candidate-b", "candidate")):
        spec = plan["binaries"][arm]
        preflight = json.loads((evidence / f"preflight-{arm}.stdout").read_text())
        if preflight.get("build_id") != spec["build_id"]:
            raise ValueError(f"{arm}: staged build ID differs")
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
            raise ValueError(f"{tag}: C1 geometry differs")
        if (input_row.get("physical_ids") != ids or
                input_row.get("physical_ids_sha256") != digest or
                job.get("prompt_tokens") != 16384 or job.get("prefill_tokens") != 16384 or
                job.get("prefill_calls") != 8 or job.get("cached_tokens") != 0 or
                job.get("output_tokens") != 128 or job.get("decode_calls") != 128 or
                job.get("finish") != "length" or complete.get("exit_code") != 0):
            raise ValueError(f"{tag}: request did not complete with frozen input")
        pp_ns, tg_ns = job.get("prefill_ns"), job.get("decode_ns")
        if type(pp_ns) is not int or pp_ns <= 0 or type(tg_ns) is not int or tg_ns <= 0:
            raise ValueError(f"{tag}: missing phase timer")
        samples[tag] = {"prefill_ns": pp_ns, "decode_ns": tg_ns,
                        "prefill_tps": 16384e9 / pp_ns, "decode_tps": 128e9 / tg_ns,
                        "first_token_ns": job.get("first_token_ns"),
                        "total_ns": job.get("total_ns"),
                        "bench_sha256": hashlib.sha256(raw).hexdigest()}
    totals = {}
    for arm in ("control", "candidate"):
        pair = [samples[f"{arm}-{suffix}"] for suffix in ("a", "b")]
        totals[arm] = {"prefill_tps": 32768e9 / sum(x["prefill_ns"] for x in pair),
                       "decode_tps": 256e9 / sum(x["decode_ns"] for x in pair)}
    delta = {key: (totals["candidate"][key] / totals["control"][key] - 1) * 100
             for key in ("prefill_tps", "decode_tps")}
    out = {"SPDX-License-Identifier": "MIT",
           "schema": "synapse-lie.glm53-kda-block-inverse-core16k-review.v1",
           "passed": True, "quality_gate_used": False, "physical_ids_sha256": digest,
           "order": ["candidate-a", "control-a", "control-b", "candidate-b"],
           "samples": samples, "aggregate": totals, "candidate_delta_percent": delta,
           "interpretation": "BAAB order alternates the two saved variants around a matched control. KDA_BLOCK_INVERSE is the only runtime switch with KDA_FUSED_PREP disabled in both arms and dispatches in prefill; decode movement is noncausal noise. Two samples per arm require stable controls for a small gain."}
    with (evidence / "independent-review.json").open("x") as stream:
        json.dump(out, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
