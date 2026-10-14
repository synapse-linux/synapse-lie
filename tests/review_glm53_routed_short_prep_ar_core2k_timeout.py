#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Independently review one incomplete AR comparison and its closure evidence."""
import hashlib
import json
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[1]
RUN = "glm53-routed-short-prep-ar-core2k-157-20261012-r1"
EVIDENCE = ROOT / "evidence" / RUN / "remote-full"
PLAN = ROOT / "config" / f"{RUN}-plan.json"
EXTERNAL = ROOT / "evidence" / RUN / "external-closure.json"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def main():
    plan_bytes = PLAN.read_bytes()
    plan_sha = digest(plan_bytes)
    plan = json.loads(plan_bytes)
    assert plan_sha == "d6934d987e0c259afda0c68241363b939fb6bd6ffb0516432eee8377dada2dc9"
    assert plan["run_id"] == RUN and plan["future_grant"] is False
    assert [x["tag"] for x in plan["commands"]] == [
        "candidate-a", "control-a", "control-b", "candidate-b"]
    assert plan["commands"][0]["argv"] == [
        "candidate/synapse-lie-bench", "--suite", "core", "--model", plan["model_path"],
        "--tokens-file", "physical-ids.json", "--context", "4096", "--chunk", "2048",
        "--users", "1", "--tg", "128", "--warmups", "0", "--repetitions", "1",
        "--timeout-ms", "680000", "--kv-cache-ram-mb", "0", "--output",
        "evidence/candidate-a.jsonl"]

    collection = read_json(EVIDENCE / "collection.json")
    id_map = {
        "candidate/synapse-lie-bench": ROOT / plan["binaries"]["candidate"]["path"],
        "parent/synapse-lie-bench": ROOT / plan["binaries"]["control"]["path"],
        "physical-ids.json": ROOT / plan["inputs"]["core2k"]["path"],
    }
    verified = []
    for relative, expected in collection["artifacts"].items():
        if relative in id_map:
            source = id_map[relative]
        elif relative.startswith("evidence/"):
            source = EVIDENCE / relative.removeprefix("evidence/")
        else:
            raise ValueError(f"unmapped collected artifact: {relative}")
        actual = digest(source.read_bytes())
        if actual != expected:
            raise ValueError(f"hash mismatch: {relative}")
        verified.append(relative)

    input_ids = json.loads((ROOT / plan["inputs"]["core2k"]["path"]).read_text())
    input_hash = digest(b"".join(struct.pack("<I", token) for token in input_ids))
    if len(input_ids) != 2048:
        raise ValueError("physical input is not 2048 IDs")

    def parse_jsonl(name):
        return [json.loads(line) for line in (EVIDENCE / name).read_text().splitlines()]

    candidate_rows = parse_jsonl("candidate-a.jsonl")
    expected_success_events = ("identity", "core_ready", "input", "job", "sample", "complete")
    if tuple(x.get("event") for x in candidate_rows) != expected_success_events:
        raise ValueError("candidate A did not complete the normal core-bench event sequence")
    identity, ready, input_event, job, sample, complete = candidate_rows
    expected_candidate_id = plan["binaries"]["candidate"]["build_id"]
    if identity.get("build_id") != expected_candidate_id or identity.get("mode") != "ar":
        raise ValueError("candidate identity differs from frozen AR plan")
    if ready.get("load_to_ready_ns", 0) <= 0:
        raise ValueError("candidate readiness timing missing")
    if input_event.get("physical_ids_sha256") != input_hash or input_event.get("physical_ids") != input_ids:
        raise ValueError("candidate physical input differs")
    if (job.get("prompt_tokens") != 2048 or job.get("prefill_tokens") != 2048 or
            job.get("prefill_calls") != 1 or job.get("cached_tokens") != 0 or
            job.get("output_tokens") != 128 or job.get("decode_calls") != 128 or
            job.get("finish") != "length" or complete.get("exit_code") != 0):
        raise ValueError("candidate request differs from frozen C1 geometry")
    if any(type(job.get(key)) is not int or job[key] <= 0 for key in ("prefill_ns", "decode_ns")):
        raise ValueError("candidate phase timing missing")

    control_rows = parse_jsonl("control-a.jsonl")
    if tuple(x.get("event") for x in control_rows) != ("identity", "core_ready"):
        raise ValueError("control A event sequence differs from timeout")
    control_result = read_json(EVIDENCE / "control-a.result.json")
    if (control_rows[0].get("build_id") != plan["binaries"]["control"]["build_id"] or
            control_result.get("exit_code") != -9 or
            "command timeout" not in control_result.get("guard_error", "") or
            len(control_result.get("observations", [])) < 690):
        raise ValueError("control timeout evidence incomplete")

    strong = read_json(EVIDENCE / "strong-closure.json")
    release = read_json(EVIDENCE / "release.json")
    external = read_json(EXTERNAL)
    if (not strong.get("passed") or release.get("event") != "window_release" or
            release.get("future_grant") is not False or
            len(release.get("original_fds_released", [])) != 5 or
            external.get("passed") is not True or external.get("checks_passed") != [True, True]):
        raise ValueError("window closure or external postflight failed")
    if digest(EVIDENCE.joinpath("strong-closure.json").read_bytes()) != \
            release.get("strong_closure_sha256"):
        raise ValueError("release does not bind to strong-closure receipt")

    report = {
        "SPDX-License-Identifier": "MIT",
        "schema": "synapse-lie.glm53-routed-short-prep-ar-core2k-timeout-review.v1",
        "passed": True,
        "review_scope": "hashes, frozen geometry, one completed candidate observation, control timeout, closure and external postflight",
        "plan_sha256": plan_sha,
        "collected_artifacts_hash_verified": len(verified),
        "physical_ids_sha256": input_hash,
        "candidate_a": {
            "prefill_tps": 2048e9 / job["prefill_ns"],
            "decode_tps": job["output_tokens"] * 1e9 / job["decode_ns"],
            "prefill_ns": job["prefill_ns"], "decode_ns": job["decode_ns"],
            "output_tokens": job["output_tokens"], "finish": job["finish"]},
        "control_a": {
            "exit_code": control_result["exit_code"],
            "timeout_seconds": 700,
            "phase_timers_present": False,
            "request_phase_located": False},
        "matched_performance_comparison_valid": False,
        "closure_passed": True,
        "external_scans_passed": 2,
        "interpretation": "One candidate request completed; matched control request timed out without phase timers. This review validates the diagnostic evidence and closure, not a speedup claim.",
    }
    out = ROOT / "evidence" / RUN / "diagnostic-review.json"
    out.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
