#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU-only verifier for matched GLM prefill/decode route samples."""
import hashlib
import json
from pathlib import Path
import struct

VARIANTS = (
    "qwen-off",
    "qwen-prefill-only",
    "qwen-decode-only",
    "qwen-both",
    "qwen-both-decode-scope-on",
)


def main():
    root = Path(".")
    evidence = root / "evidence"
    plan = json.loads((evidence / "plan.json").read_text())
    ids = json.loads((root / "physical-ids.json").read_text())
    digest = hashlib.sha256(b"".join(struct.pack("<I", value) for value in ids)).hexdigest()
    if len(ids) != 2048:
        raise ValueError("physical input is not exactly 2K tokens")
    results = {}
    for tag in VARIANTS:
        spec = plan["binaries"][tag]
        preflight = json.loads((evidence / f"preflight-{tag}.stdout").read_text())
        if preflight.get("build_id") != spec.get("build_id"):
            raise ValueError(f"{tag}: staged binary build ID differs from frozen profile")
        rows = [json.loads(line) for line in (evidence / f"{tag}.jsonl").read_text().splitlines()]
        if tuple(row.get("event") for row in rows) != (
            "identity", "core_ready", "input", "job", "sample", "complete"
        ):
            raise ValueError(f"{tag}: incomplete core event sequence")
        identity, _, input_row, job, sample, complete = rows
        if (identity.get("schema") != "synapse-lie.core-bench.v1" or
                identity.get("suite") != "core" or identity.get("mode") != "ar" or
                identity.get("synthetic") is not False or identity.get("input_kind") != "physical-tokens" or
                identity.get("build_id") != spec.get("build_id") or
                identity.get("context_capacity") != 4096 or identity.get("prefill_chunk") != 2048 or
                identity.get("users") != 1 or identity.get("output_limit") != 128 or
                identity.get("warmups") != 0 or identity.get("repetitions") != 1 or
                identity.get("cache_policy") != "off" or identity.get("mtp_draft_tokens_requested") != 0):
            raise ValueError(f"{tag}: noncanonical benchmark identity")
        if (input_row.get("physical_ids") != ids or input_row.get("physical_ids_sha256") != digest or
                job.get("prompt_tokens") != 2048 or job.get("prefill_tokens") != 2048 or
                job.get("prefill_calls") != 1 or job.get("cached_tokens") != 0 or
                job.get("output_tokens") != 128 or job.get("decode_calls") != 128 or
                job.get("finish") != "length" or complete.get("exit_code") != 0):
            raise ValueError(f"{tag}: input/request differs from frozen C1 geometry")
        pp, tg = job.get("prefill_ns"), job.get("decode_ns")
        if type(pp) is not int or pp <= 0 or type(tg) is not int or tg <= 0:
            raise ValueError(f"{tag}: missing PP/TG timers")
        results[tag] = {
            "prefill_ns": pp,
            "decode_ns": tg,
            "prefill_tps": 2048 * 1e9 / pp,
            "decode_tps": 128 * 1e9 / tg,
            "first_token_ns": job.get("first_token_ns"),
            "total_ns": job.get("total_ns"),
            "bench_sha256": hashlib.sha256((evidence / f"{tag}.jsonl").read_bytes()).hexdigest(),
        }
    matrix = {
        "qwen-prefill-only_vs_qwen-off": ("qwen-off", "qwen-prefill-only"),
        "qwen-decode-only_vs_qwen-off": ("qwen-off", "qwen-decode-only"),
        "qwen-both_vs_qwen-off": ("qwen-off", "qwen-both"),
        "decode-scope-on_vs_off": ("qwen-both", "qwen-both-decode-scope-on"),
    }
    comparisons = {}
    for name, (base, candidate) in matrix.items():
        comparisons[name] = {}
        for metric in ("prefill_tps", "decode_tps"):
            a, b = results[base][metric], results[candidate][metric]
            comparisons[name][metric] = {
                "base": a,
                "candidate": b,
                "delta_percent": (b / a - 1.0) * 100.0,
            }
    out = {
        "SPDX-License-Identifier": "MIT",
        "schema": "synapse-lie.glm53-phase-route-review.v1",
        "passed": True,
        "prompt_tokens": 2048,
        "output_tokens": 128,
        "physical_ids_sha256": digest,
        "quality_gate_used": False,
        "results": results,
        "comparisons": comparisons,
        "interpretation": "Single observation per variant is diagnostic. PP/TG are executor timers; do not treat changes in the other phase as causal unless its dispatch differs in this matrix.",
    }
    with (evidence / "independent-review.json").open("x") as stream:
        json.dump(out, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
