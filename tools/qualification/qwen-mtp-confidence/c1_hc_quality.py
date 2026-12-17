#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the three first-chunk HTTP tasks and check the compact HIP link."""
import hashlib
import json
from pathlib import Path
import re
import struct
import subprocess
import sys

import c1_hc_start as bench
import c1_task_replay as tasks
from c1_attention import release
from report import check, read, sha

PLAN = "a13b6e41d6301980004bafc234c93417db94c4734db4aa24525982d1e5914058"
FIXTURE = "a0a2d91888ed9b14ec9a756ee578204347978d9248cfcccd7b2b58f2af9720b5"
CCOB = b"CCOB\x03\x00\x01\x00"
CLANG = b"__CLANG_OFFLOAD_BUNDLE__"


def digest(data):
    return hashlib.sha256(data).hexdigest()


def unpack(data):
    try:
        from compression import zstd
    except ImportError:
        return subprocess.check_output(["zstd", "-dc"], input=data)
    return zstd.decompress(data)


def device_payload(compact, proof):
    """Rebuild the original .hip_fatbin in link order without a build tree."""
    check(sha(compact) == proof["sha256"] and compact.stat().st_size == proof["bytes"],
          "wrong compact executable")
    after = compact.read_bytes()
    packed = [m.start() for m in re.finditer(CCOB, after)]
    check(len(packed) == len(proof["objects"]) == 47 and CLANG not in after,
          "unexpected bundle count")
    result = bytearray()
    for b, entry in zip(packed, proof["objects"], strict=True):
        check(b % 4096 == 0 and b+32 <= len(after), "invalid CCOB offset")
        size, raw = struct.unpack_from("<QQ", after, b+8)
        check(size == entry["after"] and raw == entry["before"]
              and 32 < size < raw <= (32 << 20) and b+size <= len(after)
              and digest(after[b:b+size]) == entry["bundle"], "invalid CCOB record")
        payload = unpack(after[b+32:b+size])
        check(len(payload) == raw and payload.startswith(CLANG) and payload[4096:4100] == b"\x7fELF"
              and digest(payload[4096:]) == entry["image"], "offload image changed")
        result.extend(bytes(-len(result) % 4096))
        result.extend(payload)
    return result


def compare_objects(original, compact, proof, *, expected_hip=None):
    """The retained bench and HTTP server have identical native device sections."""
    data = device_payload(compact, proof)
    if expected_hip is not None:
        check(digest(data) == expected_hip, "device section mismatch")
    before = original.read_bytes()
    check(before.count(CLANG) == 47 and before.find(data) % 4096 == 0, "native bundles differ")
    return dict(objects=len(proof["objects"]), compressed_bytes=proof["bytes"], original_bytes=proof["before"],
                sha256=proof["sha256"], linker_input_sha256=proof["original"])


def report(evidence):
    root = evidence / "g01-q2-hc-compact-20261217-r1"
    remote = root / "remote"
    previous = evidence / "g01-q2-hc-start-20261217-r1"
    control = evidence / "g01-unified-gdn-q2-automatic-quality-20261216-r1"
    prior = bench.report(previous)
    plan, review, record = release(root, PLAN, prior["window"])
    original = read(control / "plan.json")
    proof = read(root / "compact.json")
    check(plan["bench_plan"] == bench.PLAN and plan["reference_quality_plan"] == FIXTURE
          == sha(control / "plan.json") and sha(root / "compact.json") == plan["build_proof_sha256"]
          and proof["original"] == read(previous / "proof.json")["server"]
          and plan["source"] == prior["source"] == read(remote / "preflight-server.stdout")["build_id"]
          and plan["grader_sha256"] == sha(Path(tasks.score.__file__))
          and sha(remote / "review.stdout") == sha(root / "offline-review.json")
          and sha(root / "window.py") == plan["runner_sha256"], "wrong provenance")
    for k in ("model_assets", "reference_inputs", "reference_tokens", "grader_sha256"):
        check(plan[k] == original[k], "fixture changed " + k)
    check(sha(remote / "serve-staggered.py") == original["assets"]["driver"]["sha256"],
          "HTTP client changed")
    device = compare_objects(previous / "remote/bench", remote / "server", proof,
                             expected_hip=read(previous / "proof.json")["hip"])
    closed = read(remote / "strong-closure.json")
    check(len(closed["scans"]) == 2 and all(not (s["listening_ports"] or s["owned_pids"]
          or s["kfd"] or any(s["groups"].values())) for s in closed["scans"]), "incomplete retirement")
    results = {}
    preparations = []
    order = ("ar-control", "mtp-control", "mtp-short")
    check([s["name"] for s in plan["work"]] ==
          ["preflight-server"] + ["quality-q2-" + arm for arm in order], "unexpected order")
    for arm in order:
        mode = arm.split("-")[0]
        key = "quality-q2-" + arm
        env = read(remote / (key+"-command.json"))["env"]
        expected = {bench.SELECTOR: "1"} if arm == "mtp-short" else {}
        check({k: v for k, v in env.items() if k.startswith("LIE_")} == expected, "extra selector")
        ready = read(remote / (key+".ready.json"))
        check(read(remote / (key+".server-identity.json")) in closed["owned_identities"]
              and read(remote / (key+".server-exit.json"))["exit"] == 0
              and ready["ready"] and ready["scheduler"]["policy"] == "cold-exclusive", key)
        results[arm] = tasks.answers(read(remote / (key+".result.json")), review["cases"][key], plan, mode)
        preparations.append(tasks.preparation((remote / (key+".server.log")).read_text().splitlines()))
    check(preparations[1] == preparations[2], "MTP preparation differs")
    comparison = tasks.compare(results["mtp-control"], results["mtp-short"])
    check(review["all_tasks_passed"] and not review["regressions"] and
          all(task["ok"] for group in results.values() for task in group.values())
          and all(set(comparison[k]) == set(tasks.TASKS) for k in ("identical_visible", "identical_counts")),
          "HTTP answer or counts changed")
    return dict(window=record, source=prior["source"], device=device, prompts=plan["reference_tokens"],
                inputs=plan["reference_inputs"], cases=results, bench_plan=bench.PLAN,
                visible=comparison["identical_visible"], counts=comparison["identical_counts"])


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, sort_keys=True))
