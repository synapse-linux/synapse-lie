#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Review the isolated GLM fused mHC decode increment without a quality gate."""
import hashlib
import json
from pathlib import Path
import struct


def main():
    evidence = Path("evidence")
    plan = json.loads((evidence / "plan.json").read_text())
    ids = json.loads(Path("physical-ids.json").read_text())
    input_spec = plan["inputs"]["core128k"]
    prompt_tokens = input_spec["token_count"]
    if len(ids) != prompt_tokens:
        raise ValueError("physical token count differs from frozen plan")
    digest = hashlib.sha256(b"".join(struct.pack("<I", value) for value in ids)).hexdigest()
    samples = {}
    for tag, arm in (("control-a", "control"), ("candidate-a", "candidate"),
                     ("candidate-b", "candidate"), ("control-b", "control")):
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
                identity.get("context_capacity") != plan["context_capacity"] or
                identity.get("prefill_chunk") != 2048 or identity.get("users") != 1 or
                identity.get("output_limit") != 128 or identity.get("warmups") != 0 or
                identity.get("repetitions") != 1 or identity.get("cache_policy") != "off" or
                identity.get("mtp_draft_tokens_requested") != 0):
            raise ValueError(f"{tag}: C1 geometry differs")
        if (input_row.get("physical_ids") != ids or
                input_row.get("physical_ids_sha256") != digest or
                job.get("prompt_tokens") != prompt_tokens or job.get("prefill_tokens") != prompt_tokens or
                job.get("prefill_calls") != (prompt_tokens + 2047) // 2048 or job.get("cached_tokens") != 0 or
                job.get("output_tokens") != 128 or job.get("decode_calls") != 128 or
                job.get("finish") != "length" or complete.get("exit_code") != 0):
            raise ValueError(f"{tag}: request did not complete with frozen input")
        pp_ns, tg_ns = job.get("prefill_ns"), job.get("decode_ns")
        if type(pp_ns) is not int or pp_ns <= 0 or type(tg_ns) is not int or tg_ns <= 0:
            raise ValueError(f"{tag}: missing phase timer")
        samples[tag] = {"prefill_ns": pp_ns, "decode_ns": tg_ns,
                        "prefill_tps": prompt_tokens * 1e9 / pp_ns, "decode_tps": 128e9 / tg_ns,
                        "first_token_ns": job.get("first_token_ns"),
                        "total_ns": job.get("total_ns"),
                        "bench_sha256": hashlib.sha256(raw).hexdigest()}
    totals = {}
    for arm in ("control", "candidate"):
        pair = [samples[f"{arm}-{suffix}"] for suffix in ("a", "b")]
        totals[arm] = {"prefill_tps": 2 * prompt_tokens * 1e9 / sum(x["prefill_ns"] for x in pair),
                       "decode_tps": 256e9 / sum(x["decode_ns"] for x in pair)}
    delta = {key: (totals["candidate"][key] / totals["control"][key] - 1) * 100
             for key in ("prefill_tps", "decode_tps")}
    out = {"SPDX-License-Identifier": "MIT",
           "schema": "synapse-lie.glm53-hc-fused-decode-core128k-review.v1",
           "passed": True, "quality_gate_used": False, "physical_ids_sha256": digest,
           "order": ["control-a", "candidate-a", "candidate-b", "control-b"],
           "samples": samples, "aggregate": totals, "candidate_delta_percent": delta,
           "interpretation": "ABBA order reduces linear drift. HC_FUSED_DECODE is the only runtime switch and dispatches in decode; prefill movement is noncausal noise. Two samples per arm screen the effect but do not statistically qualify a small gain. Token or numerical differences are diagnostic and are not performance gates."}
    with (evidence / "independent-review.json").open("x") as stream:
        json.dump(out, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
