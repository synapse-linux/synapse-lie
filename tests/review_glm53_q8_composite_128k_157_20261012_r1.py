#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Review the matched original-token GLM C1 control/candidate observations."""
import hashlib
import json
from pathlib import Path
import struct


def main():
    evidence = Path("evidence")
    plan = json.loads((evidence / "plan.json").read_text())
    ids = json.loads(Path("physical-ids.json").read_text())
    if len(ids) != 131072:
        raise ValueError("physical token count differs from the frozen plan")
    digest = hashlib.sha256(b"".join(struct.pack("<I", value) for value in ids)).hexdigest()
    results = {}
    for arm in ("control", "candidate"):
        spec = plan["binaries"][arm] if arm == "candidate" else plan["reference"]
        if arm == "candidate":
            preflight = json.loads((evidence / "preflight-candidate.stdout").read_text())
            if preflight.get("build_id") != spec["build_id"]:
                raise ValueError("candidate: staged binary build ID differs")
        raw = (evidence / f"{arm}.jsonl").read_bytes()
        if arm == "control" and hashlib.sha256(raw).hexdigest() != spec["sha256"]:
            raise ValueError("saved control bytes differ from frozen reference")
        rows = [json.loads(line) for line in raw.splitlines()]
        if tuple(row.get("event") for row in rows) != (
            "identity", "core_ready", "input", "job", "sample", "complete"
        ):
            raise ValueError(f"{arm}: incomplete core event sequence")
        identity, _, input_row, job, _, complete = rows
        if (identity.get("schema") != "synapse-lie.core-bench.v1" or
                identity.get("suite") != "core" or identity.get("mode") != "ar" or
                identity.get("synthetic") is not False or
                identity.get("input_kind") != "physical-tokens" or
                identity.get("build_id") != spec["build_id"] or
                identity.get("context_capacity") != 131200 or
                identity.get("prefill_chunk") != 2048 or identity.get("users") != 1 or
                identity.get("output_limit") != 128 or identity.get("warmups") != 0 or
                identity.get("repetitions") != 1 or identity.get("cache_policy") != "off" or
                identity.get("mtp_draft_tokens_requested") != 0):
            raise ValueError(f"{arm}: benchmark identity differs from C1 geometry")
        if (input_row.get("physical_ids") != ids or
                input_row.get("physical_ids_sha256") != digest or
                job.get("prompt_tokens") != 131072 or job.get("prefill_tokens") != 131072 or
                job.get("prefill_calls") != 64 or job.get("cached_tokens") != 0 or
                job.get("output_tokens") != 128 or job.get("decode_calls") != 128 or
                job.get("finish") != "length" or complete.get("exit_code") != 0):
            raise ValueError(f"{arm}: request did not complete with the frozen input")
        pp_ns, tg_ns = job.get("prefill_ns"), job.get("decode_ns")
        if type(pp_ns) is not int or pp_ns <= 0 or type(tg_ns) is not int or tg_ns <= 0:
            raise ValueError(f"{arm}: missing phase timer")
        results[arm] = {
            "prefill_ns": pp_ns, "decode_ns": tg_ns,
            "prefill_tps": 131072e9 / pp_ns, "decode_tps": 128e9 / tg_ns,
            "first_token_ns": job.get("first_token_ns"),
            "total_ns": job.get("total_ns"),
            "bench_sha256": hashlib.sha256(raw).hexdigest(),
        }
    comparison = {
        metric: (results["candidate"][metric] / results["control"][metric] - 1) * 100
        for metric in ("prefill_tps", "decode_tps")
    }
    output = {
        "SPDX-License-Identifier": "MIT",
        "schema": "synapse-lie.glm53-q8-composite-128k-review.v1",
        "passed": True, "physical_ids_sha256": digest,
        "quality_gate_used": False, "results": results,
        "candidate_delta_percent": comparison,
        "interpretation": "The saved control and Q8 pipeline candidate use the same 128K physical IDs, host and core geometry. Both use wave scoring and split-key attention; only the decode Q8 pipeline differs. This one-shot comparison does not establish a stable gain; no quality gate is applied.",
    }
    with (evidence / "independent-review.json").open("x") as stream:
        json.dump(output, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
