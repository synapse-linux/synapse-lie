#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Review a matched original-GLM routed small-batch preparation comparison."""
import hashlib
import json
from pathlib import Path
import struct


def main():
    evidence = Path("evidence")
    plan = json.loads((evidence / "plan.json").read_text())
    if len(plan["inputs"]) != 1:
        raise ValueError("expected one physical-token input")
    input_spec = next(iter(plan["inputs"].values()))
    prompt_tokens = input_spec["token_count"]
    if prompt_tokens != 16384:
        raise ValueError("unsupported frozen prompt geometry")
    capacity = prompt_tokens + 128
    chunk = 2048
    prefill_calls = prompt_tokens // chunk
    ids = json.loads(Path("physical-ids.json").read_text())
    if len(ids) != prompt_tokens:
        raise ValueError("physical token count differs from frozen plan")
    digest = hashlib.sha256(b"".join(struct.pack("<I", value) for value in ids)).hexdigest()
    expected_order = ("candidate-a", "control-a", "control-b", "candidate-b")
    if tuple(row["tag"] for row in plan["commands"]) != expected_order:
        raise ValueError("window order differs from the frozen comparison")
    samples = {}
    expected_ids = {"candidate": None, "control": None}
    for arm in expected_ids:
        preflight = json.loads((evidence / f"preflight-{arm}.stdout").read_text())
        expected_ids[arm] = preflight.get("build_id")
    if not (expected_ids["candidate"] or "").endswith("-routed-small-prep"):
        raise ValueError("candidate build does not identify routed small preparation")
    if (expected_ids["control"] or "").endswith("-routed-small-prep"):
        raise ValueError("control unexpectedly enables routed small preparation")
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
                identity.get("suite") != "core" or identity.get("mode") != "mtp" or
                identity.get("synthetic") is not False or
                identity.get("input_kind") != "physical-tokens" or
                identity.get("build_id") != spec["build_id"] or
                identity.get("context_capacity") != capacity or
                identity.get("prefill_chunk") != chunk or identity.get("users") != 1 or
                identity.get("output_limit") != 128 or identity.get("warmups") != 0 or
                identity.get("repetitions") != 1 or identity.get("cache_policy") != "off" or
                identity.get("mtp_draft_tokens_requested") != 3):
            raise ValueError(f"{tag}: C1 geometry differs")
        if (input_row.get("physical_ids") != ids or
                input_row.get("physical_ids_sha256") != digest or
                job.get("prompt_tokens") != prompt_tokens or
                job.get("prefill_tokens") != prompt_tokens or
                job.get("prefill_calls") != prefill_calls or
                job.get("cached_tokens") != 0 or
                complete.get("exit_code") != 0):
            raise ValueError(f"{tag}: request did not complete with frozen input")
        emitted, calls, finish = (job.get(key) for key in
                                  ("output_tokens", "decode_calls", "finish"))
        drafted, accepted = job.get("mtp_drafted_tokens"), job.get("mtp_accepted_tokens")
        if (type(emitted) is not int or not 1 <= emitted <= 128 or
                finish not in ("length", "stop") or
                type(calls) is not int or not 1 <= calls <= emitted + (finish == "stop") or
                type(drafted) is not int or not 0 <= drafted <= 3 * calls or
                type(accepted) is not int or not 0 <= accepted <= drafted or
                (finish == "length" and emitted != 128)):
            raise ValueError(f"{tag}: invalid decode completion")
        result = json.loads((evidence / f"{tag}.result.json").read_text())
        if result.get("exit_code") != 0 or result.get("guard_error") is not None:
            raise ValueError(f"{tag}: command failed")
        pp_ns, tg_ns = job.get("prefill_ns"), job.get("decode_ns")
        if type(pp_ns) is not int or pp_ns <= 0 or type(tg_ns) is not int or tg_ns <= 0:
            raise ValueError(f"{tag}: missing phase timer")
        samples[tag] = {"prefill_ns": pp_ns, "decode_ns": tg_ns,
                        "prefill_tps": prompt_tokens * 1e9 / pp_ns,
                        "decode_tps": emitted * 1e9 / tg_ns,
                        "output_tokens": emitted, "decode_calls": calls,
                        "mtp_drafted_tokens": drafted,
                        "mtp_accepted_tokens": accepted,
                        "finish": finish,
                        "first_token_ns": job.get("first_token_ns"),
                        "total_ns": job.get("total_ns"),
                        "bench_sha256": hashlib.sha256(raw).hexdigest()}
    totals = {}
    decode_comparable = len({(sample["output_tokens"], sample["finish"])
                             for sample in samples.values()}) == 1
    for arm in ("control", "candidate"):
        pair = [samples[f"{arm}-{suffix}"] for suffix in ("a", "b")]
        totals[arm] = {"prefill_tps": 2 * prompt_tokens * 1e9 /
                                      sum(x["prefill_ns"] for x in pair),
                       "decode_tps": (sum(x["output_tokens"] for x in pair) * 1e9 /
                                      sum(x["decode_ns"] for x in pair)),
                       "mtp_drafted_tokens": sum(x["mtp_drafted_tokens"] for x in pair),
                       "mtp_accepted_tokens": sum(x["mtp_accepted_tokens"] for x in pair),
                       "decode_calls": sum(x["decode_calls"] for x in pair)}
    delta = {"prefill_tps": (totals["candidate"]["prefill_tps"] /
                             totals["control"]["prefill_tps"] - 1) * 100,
             "decode_tps": ((totals["candidate"]["decode_tps"] /
                             totals["control"]["decode_tps"] - 1) * 100
                            if decode_comparable else None)}
    out = {"SPDX-License-Identifier": "MIT",
           "schema": "synapse-lie.glm53-routed-small-prep-review.v1",
           "passed": True, "quality_gate_used": False, "physical_ids_sha256": digest,
           "prompt_tokens": prompt_tokens, "context_capacity": capacity,
           "decode_comparison_valid": decode_comparable,
           "order": ["candidate-a", "control-a", "control-b", "candidate-b"],
           "samples": samples, "aggregate": totals, "candidate_delta_percent": delta,
           "interpretation": plan["review_interpretation"]}
    with (evidence / "independent-review.json").open("x") as stream:
        json.dump(out, stream, indent=2, sort_keys=True)
        stream.write("\n")


if __name__ == "__main__":
    main()
