#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU-only review for matched GLM prefill-route samples at 16K and 128K."""
import hashlib
import json
from pathlib import Path
import struct


CASES = {
    "qwen-decode-only-16k": ("qwen-decode-only", "physical-ids-16k.json", 16384, 16512),
    "qwen-both-16k": ("qwen-both", "physical-ids-16k.json", 16384, 16512),
    "qwen-decode-only-128k": ("qwen-decode-only", "physical-ids-128k.json", 131072, 131200),
    "qwen-both-128k": ("qwen-both", "physical-ids-128k.json", 131072, 131200),
}


def digest_ids(ids):
    return hashlib.sha256(b"".join(struct.pack("<I", value) for value in ids)).hexdigest()


def main():
    root = Path(".")
    evidence = root / "evidence"
    plan = json.loads((evidence / "plan.json").read_text())
    ids_by_path = {}
    for name in ("physical-ids-16k.json", "physical-ids-128k.json"):
        ids = json.loads((root / name).read_text())
        if len(ids) != (16384 if "16k" in name else 131072):
            raise ValueError(f"{name}: physical token count differs from plan")
        ids_by_path[name] = ids

    results = {}
    for tag, (binary_name, input_name, prompt_tokens, capacity) in CASES.items():
        spec = plan["binaries"][binary_name]
        preflight_tag = f"preflight-{binary_name}"
        preflight = json.loads((evidence / f"{preflight_tag}.stdout").read_text())
        if preflight.get("build_id") != spec.get("build_id"):
            raise ValueError(f"{tag}: staged binary build ID differs from frozen profile")
        rows = [json.loads(line) for line in (evidence / f"{tag}.jsonl").read_text().splitlines()]
        if tuple(row.get("event") for row in rows) != (
            "identity", "core_ready", "input", "job", "sample", "complete"
        ):
            raise ValueError(f"{tag}: incomplete core event sequence")
        identity, _, input_row, job, sample, complete = rows
        ids = ids_by_path[input_name]
        digest = digest_ids(ids)
        if (identity.get("schema") != "synapse-lie.core-bench.v1" or
                identity.get("suite") != "core" or identity.get("mode") != "ar" or
                identity.get("synthetic") is not False or identity.get("input_kind") != "physical-tokens" or
                identity.get("build_id") != spec.get("build_id") or
                identity.get("context_capacity") != capacity or identity.get("prefill_chunk") != 2048 or
                identity.get("users") != 1 or identity.get("output_limit") != 128 or
                identity.get("warmups") != 0 or identity.get("repetitions") != 1 or
                identity.get("cache_policy") != "off" or identity.get("mtp_draft_tokens_requested") != 0):
            raise ValueError(f"{tag}: benchmark identity differs from frozen C1 geometry")
        if (input_row.get("physical_ids") != ids or input_row.get("physical_ids_sha256") != digest or
                job.get("prompt_tokens") != prompt_tokens or job.get("prefill_tokens") != prompt_tokens or
                job.get("prefill_calls") != (prompt_tokens + 2047) // 2048 or
                job.get("cached_tokens") != 0 or job.get("output_tokens") != 128 or
                job.get("decode_calls") != 128 or job.get("finish") != "length" or
                complete.get("exit_code") != 0):
            raise ValueError(f"{tag}: physical input or measured request differs from plan")
        pp_ns, tg_ns = job.get("prefill_ns"), job.get("decode_ns")
        if type(pp_ns) is not int or pp_ns <= 0 or type(tg_ns) is not int or tg_ns <= 0:
            raise ValueError(f"{tag}: missing PP/TG phase timers")
        results[tag] = {
            "prompt_tokens": prompt_tokens,
            "prefill_ns": pp_ns,
            "decode_ns": tg_ns,
            "prefill_tps": prompt_tokens * 1e9 / pp_ns,
            "decode_tps": 128 * 1e9 / tg_ns,
            "first_token_ns": job.get("first_token_ns"),
            "total_ns": job.get("total_ns"),
            "bench_sha256": hashlib.sha256((evidence / f"{tag}.jsonl").read_bytes()).hexdigest(),
        }

    comparisons = {}
    for context in ("16k", "128k"):
        base, candidate = f"qwen-decode-only-{context}", f"qwen-both-{context}"
        comparisons[context] = {}
        for metric in ("prefill_tps", "decode_tps"):
            a, b = results[base][metric], results[candidate][metric]
            comparisons[context][metric] = {
                "decode-only": a,
                "prefill-on": b,
                "delta_percent": (b / a - 1.0) * 100.0,
            }

    out = {
        "SPDX-License-Identifier": "MIT",
        "schema": "synapse-lie.glm53-phase-prefill-highctx-review.v1",
        "passed": True,
        "contexts": [16384, 131072],
        "output_tokens": 128,
        "physical_ids_sha256": {
            name: digest_ids(ids) for name, ids in ids_by_path.items()
        },
        "quality_gate_used": False,
        "results": results,
        "comparisons": comparisons,
        "interpretation": "One C1 observation per arm is diagnostic. Decode Qwen projections and both GPU scopes are held on in every arm; only Qwen prefill projections change. PP is the target metric. TG movement is observed as a regression check, not a prefill causal claim.",
    }
    with (evidence / "independent-review.json").open("x") as stream:
        json.dump(out, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
