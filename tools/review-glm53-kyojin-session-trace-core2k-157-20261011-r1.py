#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Independent validator for one canonical GLM 2K session-trace sample."""

import hashlib
import json
from pathlib import Path
import struct


def main():
    evidence = Path("evidence")
    rows = [json.loads(line) for line in (evidence / "bench.jsonl").read_text().splitlines()]
    expected = ("identity", "core_ready", "input", "job", "sample", "complete")
    if tuple(row.get("event") for row in rows) != expected:
        raise ValueError("incomplete core event sequence")
    identity, _, input_row, job, sample, complete = rows
    ids = json.loads((Path("physical-ids.json")).read_text())
    digest = hashlib.sha256(b"".join(struct.pack("<I", value) for value in ids)).hexdigest()
    if (len(ids) != 2048 or input_row.get("physical_ids") != ids or
            input_row.get("physical_ids_sha256") != digest):
        raise ValueError("physical input differs from the frozen 2K corpus")
    if (identity.get("schema") != "synapse-lie.core-bench.v1" or
            identity.get("suite") != "core" or identity.get("mode") != "ar" or
            identity.get("synthetic") is not False or identity.get("input_kind") != "physical-tokens" or
            identity.get("context_capacity") != 4096 or identity.get("prefill_chunk") != 2048 or
            identity.get("users") != 1 or identity.get("output_limit") != 128 or
            identity.get("warmups") != 0 or identity.get("repetitions") != 1 or
            identity.get("cache_policy") != "off" or identity.get("mtp_draft_tokens_requested") != 0):
        raise ValueError("benchmark identity differs from frozen geometry")
    if (job.get("prompt_tokens") != 2048 or job.get("prefill_tokens") != 2048 or
            job.get("prefill_calls") != 1 or job.get("cached_tokens") != 0 or
            job.get("output_tokens") != 128 or job.get("decode_calls") != 128 or
            job.get("finish") != "length" or complete.get("exit_code") != 0):
        raise ValueError("incomplete or noncanonical request")
    prefill_ns, decode_ns = job.get("prefill_ns"), job.get("decode_ns")
    if type(prefill_ns) is not int or prefill_ns <= 0 or type(decode_ns) is not int or decode_ns <= 0:
        raise ValueError("missing canonical PP/TG timers")
    trace_rows=[]
    for line in (evidence / "candidate.stderr").read_text().splitlines():
        if not line.startswith("{"):
            continue
        row=json.loads(line)
        if row.get("event")=="glm53_session_open_timing":
            trace_rows.append(row)
    if len(trace_rows)!=1:
        raise ValueError("expected exactly one GLM session-open trace")
    trace=trace_rows[0]
    phase_keys=("plan_ns","payload_open_ns","gpu_open_ns","weight_register_ns",
                "weight_views_ns","state_alloc_ns","mtp_alloc_ns","operator_alloc_ns",
                "batch_alloc_ns","identity_check_ns","total_ns")
    if trace.get("status")!=0 or trace.get("context")!=4096 or trace.get("chunk")!=2048 or trace.get("mtp") is not False or any(type(trace.get(k)) is not int or trace[k]<0 for k in phase_keys):
        raise ValueError("invalid session-open phase timing record")
    if sum(trace[k] for k in phase_keys[:-1]) > trace["total_ns"]:
        raise ValueError("session phase totals exceed elapsed session open")
    result = {
        "schema": "synapse-lie.glm53-kyojin-core2k-review.v1",
        "SPDX-License-Identifier": "MIT",
        "passed": True,
        "prompt_tokens": 2048,
        "context_capacity": 4096,
        "chunk_tokens": 2048,
        "output_tokens": 128,
        "input_ids_sha256": digest,
        "bench_sha256": hashlib.sha256((evidence / "bench.jsonl").read_bytes()).hexdigest(),
        "prefill_ns": prefill_ns,
        "decode_ns": decode_ns,
        "prefill_tps": 2048 * 1e9 / prefill_ns,
        "decode_tps": 128 * 1e9 / decode_ns,
        "quality_gate_used": False,
        "session_open_trace": trace,
        "session_stderr_sha256": hashlib.sha256((evidence / "candidate.stderr").read_bytes()).hexdigest(),
    }
    with (evidence / "independent-review.json").open("x") as stream:
        json.dump(result, stream, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
