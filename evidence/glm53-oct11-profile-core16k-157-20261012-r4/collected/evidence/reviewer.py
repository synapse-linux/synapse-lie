#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Review four identical AR samples of the rebuilt Oct-11 GLM profile."""

import hashlib
import json
import statistics
import struct
from pathlib import Path


def read_json(path):
    return json.loads(Path(path).read_text())


def main():
    evidence = Path("evidence")
    plan = read_json(evidence / "plan.json")
    ids = read_json(Path("physical-ids.json"))
    if len(ids) != 16384:
        raise ValueError("physical token count differs from frozen plan")
    digest = hashlib.sha256(b"".join(struct.pack("<I", value) for value in ids)).hexdigest()
    expected = tuple(f"profile-{n}" for n in "abcd")
    if tuple(row["tag"] for row in plan["commands"]) != expected:
        raise ValueError("commands are not four ordered samples of the full profile")
    binary = plan["binaries"]["profile"]
    preflight_tags = ("preflight-profile-a", "preflight-profile-b")
    for tag in preflight_tags:
        identity = read_json(evidence / f"{tag}.stdout")
        if (identity.get("build_id") != binary["build_id"] or
                identity.get("mode") != "ar" or "MTP" not in identity.get("unsupported", "")):
            raise ValueError(f"{tag}: wrong build or MTP-capable execution mode")

    samples = {}
    for tag in expected:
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
                identity.get("build_id") != binary["build_id"] or
                identity.get("context_capacity") != 16512 or
                identity.get("prefill_chunk") != 2048 or identity.get("users") != 1 or
                identity.get("output_limit") != 128 or identity.get("warmups") != 0 or
                identity.get("repetitions") != 1 or identity.get("cache_policy") != "off" or
                identity.get("mtp_draft_tokens_requested") != 0):
            raise ValueError(f"{tag}: benchmark geometry or AR/no-MTP mode differs")
        if (input_row.get("physical_ids") != ids or
                input_row.get("physical_ids_sha256") != digest or
                job.get("prompt_tokens") != 16384 or job.get("prefill_tokens") != 16384 or
                job.get("prefill_calls") != 8 or job.get("cached_tokens") != 0 or
                complete.get("exit_code") != 0):
            raise ValueError(f"{tag}: wrong physical prompt, cache state or completion")
        emitted, calls, finish = (job.get(key) for key in
                                  ("output_tokens", "decode_calls", "finish"))
        if (type(emitted) is not int or not 1 <= emitted <= 128 or
                finish not in ("length", "stop") or calls != emitted + (finish == "stop") or
                (finish == "length" and emitted != 128)):
            raise ValueError(f"{tag}: malformed decode completion")
        command = read_json(evidence / f"{tag}.result.json")
        if command.get("exit_code") != 0 or command.get("guard_error") is not None:
            raise ValueError(f"{tag}: command failed")
        pp_ns, tg_ns = job.get("prefill_ns"), job.get("decode_ns")
        if type(pp_ns) is not int or pp_ns <= 0 or type(tg_ns) is not int or tg_ns <= 0:
            raise ValueError(f"{tag}: missing phase timer")
        samples[tag] = {
            "prefill_ns": pp_ns, "decode_ns": tg_ns,
            "prefill_tps": 16384e9 / pp_ns,
            "decode_tps": emitted * 1e9 / tg_ns,
            "output_tokens": emitted, "decode_calls": calls, "finish": finish,
            "first_token_ns": job.get("first_token_ns"),
            "total_ns": job.get("total_ns"),
            "bench_sha256": hashlib.sha256(raw).hexdigest(),
        }

    def summary(key):
        values = [row[key] for row in samples.values()]
        total = (len(samples) * 16384 if key == "prefill_tps" else
                 sum(row["output_tokens"] for row in samples.values()))
        elapsed = sum(row["prefill_ns" if key == "prefill_tps" else "decode_ns"]
                      for row in samples.values())
        return {"per_request_median_tps": statistics.median(values),
                "elapsed_aggregate_tps": total * 1e9 / elapsed,
                "min_tps": min(values), "max_tps": max(values)}

    output = {
        "SPDX-License-Identifier": "MIT",
        "schema": "synapse-lie.glm53-oct11-profile-core16k-review.v1",
        "passed": True,
        "quality_gate_used": False,
        "physical_ids_sha256": digest,
        "sample_order": list(expected),
        "samples": samples,
        "aggregate": {
            "prefill": summary("prefill_tps"),
            "decode": summary("decode_tps"),
        },
        "interpretation": plan["review_interpretation"],
    }
    with (evidence / "independent-review.json").open("x") as stream:
        json.dump(output, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
