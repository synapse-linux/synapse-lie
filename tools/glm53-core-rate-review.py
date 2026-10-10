#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Independently review one original-model GLM core JSONL rate sample."""

import argparse
import hashlib
import json
from pathlib import Path
import struct


EVENTS = ("identity", "core_ready", "input", "job", "sample", "complete")


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def ids_hash(ids):
    if not isinstance(ids, list) or not all(type(x) is int and 0 <= x < 2**32 for x in ids):
        raise ValueError("Invalid physical token IDs")
    digest = hashlib.sha256()
    for value in ids:
        digest.update(struct.pack("<I", value))
    return digest.hexdigest()


def output_ids_hash(ids):
    ids_hash(ids)  # Validate the same unsigned token-ID domain as the input.
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def review(bench, input_file, prompt_tokens, context, output_tokens=128,
           chunk_tokens=2048):
    if (chunk_tokens <= 0 or prompt_tokens <= 0 or prompt_tokens % chunk_tokens or
            context < prompt_tokens + output_tokens or output_tokens != 128):
        raise ValueError("Invalid chunk/TG128 prompt geometry")
    raw = [json.loads(line) for line in bench.read_text().splitlines()]
    if tuple(row.get("event") for row in raw) != EVENTS:
        raise ValueError("Incomplete or unexpected core benchmark event sequence")
    identity, _, input_row, job, sample, complete = raw
    expected_ids = json.loads(input_file.read_text())
    if len(expected_ids) != prompt_tokens or len(input_row.get("physical_ids", [])) != prompt_tokens:
        raise ValueError("Physical prompt length differs")
    expected_hash = ids_hash(expected_ids)
    if input_row["physical_ids"] != expected_ids or input_row["physical_ids_sha256"] != expected_hash:
        raise ValueError("Physical token input differs")
    if (identity.get("schema") != "synapse-lie.core-bench.v1" or
            identity.get("suite") != "core" or identity.get("mode") != "ar" or
            not identity.get("provider", "").startswith("LIE-owned-GLM53") or
            identity.get("synthetic") is not False or
            identity.get("input_kind") != "physical-tokens" or
            identity.get("context_capacity") != context or
            identity.get("prefill_chunk") != chunk_tokens or
            identity.get("users") != 1 or identity.get("output_limit") != output_tokens or
            identity.get("warmups") != 0 or identity.get("repetitions") != 1 or
            identity.get("cache_policy") != "off" or
            identity.get("mtp_draft_tokens_requested") != 0):
        raise ValueError("Core benchmark identity differs")
    if (input_row.get("prompt_tokens") != prompt_tokens or
            job.get("rep") != 0 or job.get("warmup") != 0 or job.get("user") != 0 or
            job.get("prompt_tokens") != prompt_tokens or
            job.get("prefill_tokens") != prompt_tokens or
            job.get("prefill_calls") != prompt_tokens // chunk_tokens or
            job.get("cached_tokens") != 0 or
            job.get("output_tokens") != output_tokens or
            job.get("decode_calls") != output_tokens or
            job.get("max_decode_output_tokens") != 1 or
            job.get("mtp_drafted_tokens") != 0 or job.get("mtp_accepted_tokens") != 0 or
            job.get("finish") != "length" or
            not isinstance(job.get("output_ids"), list) or
            len(job["output_ids"]) != output_tokens or
            sample.get("output_tokens") != output_tokens or
            sample.get("users") != 1 or sample.get("cache_hits") != 0 or
            complete.get("exit_code") != 0):
        raise ValueError("Incomplete, cached, or noncanonical core request")
    prefill_ns, decode_ns = job.get("prefill_ns"), job.get("decode_ns")
    if (type(prefill_ns) is not int or prefill_ns <= 0 or
            type(decode_ns) is not int or decode_ns <= 0):
        raise ValueError("Invalid prefill/decode timers")
    return {
        "schema": "synapse-lie.glm53-core-rate-review.v1",
        "SPDX-License-Identifier": "MIT",
        "scope": "One complete C1 GLM provider core JSONL sample; parent receipt needed for original-model identity; no cross-host parity or statistical claim",
        "bench_sha256": sha256(bench),
        "input_file_sha256": sha256(input_file),
        "input_ids_sha256": expected_hash,
        "output_ids_sha256": output_ids_hash(job["output_ids"]),
        "prompt_tokens": prompt_tokens,
        "context_capacity": context,
        "prefill_chunk": chunk_tokens,
        "output_tokens": output_tokens,
        "prefill_ns": prefill_ns,
        "decode_ns": decode_ns,
        "prefill_tps": prompt_tokens * 1e9 / prefill_ns,
        "decode_tps": output_tokens * 1e9 / decode_ns,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bench", type=Path, required=True)
    parser.add_argument("--input-file", type=Path, required=True)
    parser.add_argument("--prompt-tokens", type=int, required=True)
    parser.add_argument("--context", type=int, required=True)
    parser.add_argument("--chunk", type=int, default=2048)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    result = review(args.bench, args.input_file, args.prompt_tokens, args.context,
                    chunk_tokens=args.chunk)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
