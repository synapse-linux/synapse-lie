#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare the released Point UD run with the historical multi-user subset."""
from hashlib import sha256
import json
from pathlib import Path
from statistics import median
import sys

REFERENCE = Path(__file__).resolve().parents[2] / "docs/benchmarks/2026-10-02/strix-point/rocm10-distrobox-multi/input/lie"
PLAN = "bc87522508ff7ae61c347b68c403bee51190a03880064333d3e729eb5e40b0bf"
RELEASE = "0ce1cbe5365ee29bbecdb561cf04ae452ca855f22f0e0fe59854285fc42b664c"


def check(ok, detail):
    if not ok:
        raise ValueError(detail)


def sha(path):
    return sha256(path.read_bytes()).hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def difference(left, right):
    check(len(left) == len(right) == 128, "TG128 required")
    return next((dict(index=i, left=a, right=b) for i, (a, b) in
                 enumerate(zip(left, right)) if a != b), None)


def measure(events, users, expected):
    def group(event):
        return [v for v in events if v["event"] == event and v["users"] == users]

    prompt, = group("input")
    load, = group("model_loaded")
    check(prompt["context_capacity"] == load["context_capacity"] == 4096 and
          prompt["physical_ids"] == expected and len(expected) == 2048 and
          prompt["depth"] == 0, "input differs")
    samples = group("sample")
    check(len(samples) == 4, "incomplete repetitions")
    witness = samples[0]
    for i, s in enumerate(samples):
        check(s["warmup"] == (i == 0) and s["rep"] == i and s["depth"] == s["cache_tokens"] == 0
              and s["prefill_tokens_per_user"] == 2048 and s["output_tokens"] == users * 128
              and s["finite_frontiers"] and s["identical_input_peers_verified"]
              and s["prefill_ns"] > 0 and s["decode_ns"] > 0, "invalid sample")
        check(all(s[k] == witness[k] for k in ("output_ids", "prefill_logits_sha256",
              "decode_logits_sha256", "decode_batches", "decode_single_calls", "decode_batch_rows")),
              "unstable repeated sample")
    result = {k: witness[k] for k in ("prefill_logits_sha256", "decode_logits_sha256",
              "decode_batches", "decode_single_calls", "decode_batch_rows")}
    for phase, tokens in (("prefill", 2048), ("decode", 128)):
        times = [s[phase + "_ns"] for s in samples]
        rates = [tokens * users * 1e9 / ns for ns in times[1:]]
        result[phase] = dict(ns_including_warmup=times, rates=rates, median=median(rates))
    return result, witness["output_ids"]


def report(scope):
    remote = scope / "remote"
    post = read(scope / "post-check.log")
    release = read(remote / "release.json")
    strong = read(remote / "strong.json")
    check(sha(remote / "release.json") == post["release"] == RELEASE and
          sha(remote / "strong.json") == release["strong"] and not release["future_grant"]
          and strong["passed"] and strong["container_retired"] and strong["unchanged"]
          and strong["kfd_scans"] == [[], []], "closure")
    check(len(post["scans"]) == 2 and post["scans"][0] < post["scans"][1] and
          all(post[k] for k in ("owned_gone", "original_lock_reacquired", "unchanged",
                                 "kfd_empty")), "external check")
    for name, digest in strong["files"].items():
        check(Path(name).name == name and sha(remote / name) == digest, name)
    plan = read(remote / "manifest.json")
    old = read(REFERENCE / "manifest.json")
    check(sha(remote / "manifest.json") == PLAN and plan["historical_sha256"] ==
          sha(REFERENCE / "result.json") and plan["image"] == old["image"] and
          plan["model_plan"] == old["model_plan"], "input provenance")
    expected = next(x for x in rows(REFERENCE / "measurements.jsonl") if x["event"] == "input")
    data, ids = {}, {}
    for label, root in (("historical", REFERENCE), ("current", remote)):
        result = read(root / "result.json")
        check(result["exit_code"] == result["child_exit_code"] == 0 and
              result["models_before"] == result["models_after"] == plan["model_stat"]
              and result["model_attempted"] and not result["cleanup_failures"], "model run")
        events = rows(root / "measurements.jsonl")
        identity = events[0]
        check(events[-1]["event"] == "complete" and events[-1]["exit_code"] == 0 and
              not identity["synthetic"] and identity["suite"] == "multi" and identity["mode"] == "ar"
              and identity["execution"] == "LIE-reactive-ready-batch" and
              identity["prefill_chunk"] == identity["pp_target"] == 2048 and
              identity["output_limit"] == 128, "benchmark identity")
        telemetry = rows(root / "telemetry.jsonl")
        active = [s for s in telemetry if s["kernel_kfd"]]
        check(active and any(s["gpu"]["gpu_busy_percent"] > 0 for s in active), "no GPU evidence")
        if root == remote:
            check(identity["build_id"] == plan["source_commit"] and
                  {p for s in active for p in s["kernel_kfd"]} == {result["container_host_pid"]},
                  "Point build or owner")
        data[label] = dict(measurements_sha256=sha(root / "measurements.jsonl"),
                           source=read(root / "manifest.json")["source_commit"],
                           transport=read(root / "manifest.json")["transport"],
                           peak_sensor_c=max(t["value_c"] for s in telemetry for t in s["temperatures"]),
                           peak_device_gtt_bytes=max(s["gpu"]["mem_info_gtt_used"] for s in telemetry),
                           kfd_samples=len(active))
        ids[label] = {}
        for case, width in (("C1", 1), ("C8", 8)):
            data[label][case], ids[label][case] = measure(events, width, expected["physical_ids"])
        data[label]["first_C1_C8_difference"] = difference(ids[label]["C1"], ids[label]["C8"])
    for case in ("C1", "C8"):
        data[case] = dict(first_difference=difference(ids["historical"][case], ids["current"][case]),
                          delta_pct={k: 100 * (data["current"][case][k]["median"] /
                                     data["historical"][case][k]["median"] - 1)
                                     for k in ("prefill", "decode")})
    return dict(plan_sha256=PLAN, release_sha256=RELEASE, strong_sha256=release["strong"],
                image=plan["image"], model_revision=plan["model_plan"]["revision"],
                input_sha256=expected["physical_ids_sha256"], benchmark_sha256=
                plan["artifacts"]["runtime/bin/synapse-lie-bench"], results=data)


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, sort_keys=True))
