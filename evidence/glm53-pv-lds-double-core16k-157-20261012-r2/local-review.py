#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Independent local review of the collected PV-LDS-double screen artifacts."""

import hashlib
import json
import statistics
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parent
REMOTE = ROOT / "remote-run"
WORKTREE = Path(__file__).resolve().parents[2]


def read(path):
    return json.loads(path.read_text())


def sha(data):
    return hashlib.sha256(data).hexdigest()


plan = read(REMOTE / "plan.json")
coord = read(REMOTE / "coordination.json")
assert coord["plan_sha256"] == sha((REMOTE / "plan.json").read_bytes())
pair = read(WORKTREE / "config" / "glm53-kyojin-roadmap-build-pair-20261012.json")
comparison = next(row for row in pair["comparisons"] if row["name"] == "composed Kyojin baseline with IQ2 scale reuse to sparse PV LDS double buffering")
assert comparison["only_option_delta"] == "LIE_GLM53_PV_LDS_DOUBLE OFF->ON"
assert pair["artifacts"]["scale_reuse"]["binary_sha256"] == plan["binaries"]["control"]["sha256"]
assert pair["artifacts"]["pv_lds_double"]["binary_sha256"] == plan["binaries"]["candidate"]["sha256"]

physical_ids_path = WORKTREE / "evidence" / "glm53-existing-bench-input-16384-r1" / "physical-ids.json"
ids = read(physical_ids_path)
ids_sha = sha(b"".join(struct.pack("<I", token) for token in ids))
assert len(ids) == 16384
assert sha(physical_ids_path.read_bytes()) == plan["inputs"]["core16k"]["sha256"]
collection = read(REMOTE / "run-collection.json")["artifacts"]
sample_order = ("control-a", "candidate-a", "candidate-b", "control-b")
arms = {"control-a": "control", "control-b": "control", "candidate-a": "candidate", "candidate-b": "candidate"}
samples = {}
for tag in sample_order:
    raw = (REMOTE / f"{tag}.jsonl").read_bytes()
    assert collection[f"evidence/{tag}.jsonl"] == sha(raw)
    rows = [json.loads(line) for line in raw.splitlines()]
    assert tuple(row.get("event") for row in rows) == ("identity", "core_ready", "input", "job", "sample", "complete")
    identity, _, input_row, job, _, complete = rows
    spec = plan["binaries"][arms[tag]]
    assert identity["build_id"] == spec["build_id"]
    assert identity["suite"] == "core" and identity["mode"] == "ar" and identity["synthetic"] is False
    assert identity["context_capacity"] == 16512 and identity["prefill_chunk"] == 2048
    assert identity["users"] == 1 and identity["output_limit"] == 128
    assert identity["cache_policy"] == "off" and identity["mtp_draft_tokens_requested"] == 0
    assert input_row["physical_ids"] == ids and input_row["physical_ids_sha256"] == ids_sha
    assert job["prompt_tokens"] == job["prefill_tokens"] == 16384 and job["prefill_calls"] == 8
    assert job["cached_tokens"] == 0 and complete["exit_code"] == 0
    assert read(REMOTE / f"{tag}.result.json")["exit_code"] == 0
    assert 0 < job["output_tokens"] <= 128 and job["decode_calls"] == job["output_tokens"]
    samples[tag] = {"arm": arms[tag], "prefill_ns": job["prefill_ns"], "decode_ns": job["decode_ns"],
                    "output_tokens": job["output_tokens"], "first_token_ns": job["first_token_ns"],
                    "total_ns": job["total_ns"], "prefill_tps": 16384e9/job["prefill_ns"],
                    "decode_tps": job["output_tokens"]*1e9/job["decode_ns"], "jsonl_sha256": sha(raw)}

aggregate = {}
for arm in ("control", "candidate"):
    rows = [samples[tag] for tag in sample_order if samples[tag]["arm"] == arm]
    aggregate[arm] = {
        "prefill_tps": 32768e9 / sum(row["prefill_ns"] for row in rows),
        "decode_tps": sum(row["output_tokens"] for row in rows)*1e9 / sum(row["decode_ns"] for row in rows),
        "prefill_per_request_median_tps": statistics.median(row["prefill_tps"] for row in rows),
        "decode_per_request_median_tps": statistics.median(row["decode_tps"] for row in rows),
    }
delta = {phase: (aggregate["candidate"][key] / aggregate["control"][key] - 1)*100
         for phase, key in (("prefill_percent", "prefill_tps"), ("decode_percent", "decode_tps"))}
closure = read(REMOTE / "strong-closure.json")
release = read(REMOTE / "release.json")
assert closure["passed"] and closure["errors"] == []
assert release["event"] == "window_release" and release["future_grant"] is False
assert release["passed"] is False  # local reviewer path error aborted qualification after successful workload
result = {
    "SPDX-License-Identifier": "MIT",
    "schema": "synapse-lie.glm53-pv-lds-double-posthoc-review.v1",
    "passed": True,
    "qualification_status": "diagnostic_only_runner_review_path_error",
    "runner_review_failure": "reviewer looked for the pinned build-pair config at a repository-relative path that was not staged on the remote host",
    "quality_gate_used": False,
    "physical_ids_sha256": ids_sha,
    "sample_order": list(sample_order),
    "samples": samples,
    "aggregate": aggregate,
    "candidate_delta_percent": delta,
    "strong_closure_sha256": sha((REMOTE / "strong-closure.json").read_bytes()),
    "release_sha256": sha((REMOTE / "release.json").read_bytes()),
    "interpretation": "Candidate improves PP in this small diagnostic screen; TG is effectively flat. Do not promote a TG route from this result. Workload commands all exited 0; automated runner qualification failed only at reviewer file lookup, so candidate remains unqualified pending a corrected review/measurement.",
}
(ROOT / "local-independent-review.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
print(json.dumps(result, indent=2, sort_keys=True))
