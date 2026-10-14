#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU-only integrity and performance-record review for an incomplete GLM ABBA."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
REMOTE = HERE / "remote-evidence"
PLAN = json.loads((REMOTE / "plan.json").read_text())
RUN_ID = PLAN["run_id"]

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def read_rows(name):
    return [json.loads(line) for line in (REMOTE / name).read_text().splitlines()]

plan_path = Path("config") / f"{RUN_ID}-plan.json"
assert sha(plan_path) == json.loads(Path(PLAN["coordination_file"]).read_text())["plan_sha256"]
assert PLAN["no_quality_gate"] is True
assert [x["tag"] for x in PLAN["commands"]] == ["candidate-a", "control-a", "control-b", "candidate-b"]
collection = json.loads((REMOTE / "collection.json").read_text())["artifacts"]
local_paths = {
    "candidate/synapse-lie-bench": Path(PLAN["binaries"]["candidate"]["path"]),
    "parent/synapse-lie-bench": Path(PLAN["binaries"]["control"]["path"]),
    "physical-ids.json": Path(PLAN["inputs"]["physical_ids"]["path"]),
}
for rel, expected in collection.items():
    if rel.startswith("evidence/"):
        actual = REMOTE / rel.removeprefix("evidence/")
    else:
        actual = local_paths[rel]
    assert sha(actual) == expected, f"artifact hash mismatch: {rel}"

ids = json.loads(local_paths["physical-ids.json"].read_text())
assert len(ids) == 16384
candidate = read_rows("candidate-a.jsonl")
assert [x.get("event") for x in candidate] == ["identity", "core_ready", "input", "job", "sample", "complete"]
identity = candidate[0]
input_row = candidate[2]
job = candidate[3]
assert identity["build_id"] == PLAN["binaries"]["candidate"]["build_id"]
assert identity["mode"] == "ar" and identity["synthetic"] is False
assert identity["context_capacity"] == 16512 and identity["prefill_chunk"] == 2048
assert identity["users"] == 1 and identity["output_limit"] == 128 and identity["cache_policy"] == "off"
assert input_row["prompt_tokens"] == 16384 and input_row["physical_ids"] == ids
assert job["prefill_tokens"] == 16384 and job["prefill_calls"] == 8 and job["cached_tokens"] == 0
assert job["output_tokens"] == 128 and job["finish"] == "length"
assert json.loads((REMOTE / "candidate-a.result.json").read_text())["exit_code"] == 0

control = read_rows("control-a.jsonl")
assert [x.get("event") for x in control] == ["identity", "core_ready", "partial", "failed"]
partial = control[2]
assert partial["elapsed_ns"] >= 1_000_000_000_000
assert partial["jobs"][0]["generated_tokens"] == 0
control_result = json.loads((REMOTE / "control-a.result.json").read_text())
assert control_result["exit_code"] == 1 and "command timeout" in control_result["guard_error"]
assert not any((REMOTE / name).exists() for name in ("control-b.jsonl", "candidate-b.jsonl"))

strong = json.loads((REMOTE / "strong-closure.json").read_text())
release = json.loads((REMOTE / "release.json").read_text())
assert strong["passed"] and strong["errors"] == []
assert len(strong["original_fds"]) == 5
assert release["event"] == "window_release" and release["passed"] is False
assert release["future_grant"] is False
assert sha(REMOTE / "strong-closure.json") == release["strong_closure_sha256"]
assert sha(REMOTE / "collection.json") == release["collection_sha256"]

pp = 16384e9 / job["prefill_ns"]
tg = job["output_tokens"] * 1e9 / job["decode_ns"]
review = {
    "SPDX-License-Identifier": "MIT",
    "schema": "synapse-lie.glm53-kyojin-ar-incomplete-window-review.v1",
    "passed": True,
    "quality_gate_used": False,
    "collection_artifacts_verified": len(collection),
    "plan_sha256": sha(plan_path),
    "candidate_a": {"complete": True, "prompt_tokens": 16384, "prefill_calls": 8,
                    "prefill_ns": job["prefill_ns"], "decode_ns": job["decode_ns"],
                    "output_tokens": 128, "prefill_tps": pp, "decode_tps": tg,
                    "total_ns": job["total_ns"]},
    "control_a": {"complete": False, "timeout_ns": partial["elapsed_ns"],
                   "generated_tokens": 0, "events": [x["event"] for x in control]},
    "comparison_valid": False,
    "conclusion": "One candidate point is retained as a single observation; the control timed out before producing a token. No paired PP or TG delta is calculable. This does not qualify the integrated profile or invalidate it on quality grounds.",
    "strong_closure_sha256": sha(REMOTE / "strong-closure.json"),
    "release_sha256": sha(REMOTE / "release.json"),
}
out=HERE / "independent-review.json"
out.write_text(json.dumps(review, indent=2, sort_keys=True)+"\n")
print(json.dumps(review, sort_keys=True))
