#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the Q2 HC default against its explicit opt-out from sealed files."""
import json
from pathlib import Path
import sys
import tempfile

import c1_hc_quality as quality
import c1_hc_start as bench
from c1_attention import release
from report import check, read, sha
from seed_peers.images import compare_objects, extract
from serving_images import signature

PLAN = "25b38d70f4dc1b72cb13a83d8bdcaf87f7881dfd0368a746e6613577dbf37ed8"
SOURCE = "d5d67001f3d95aa9d8ebddb26a8e087cf9045015"


def device_proof(previous, packed, proof, compact):
    data = quality.device_payload(packed, compact)
    check(quality.digest(data) == proof["hip"], "wrong original HIP section")
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        old = extract(previous, folder / "old")
        offset, new = 0, []
        for i, obj in enumerate(compact["objects"]):
            offset += -offset % 4096
            path = folder / f"co{i:02d}.hsaco"
            path.write_bytes(data[offset+4096:offset+obj["before"]])
            offset += obj["before"]
            new.append(path)
        check(offset == len(data) and compare_objects(old, new) == proof["relocations"],
              "unexpected code or descriptor change")
        entries = 0
        for a, b in zip(old, new, strict=True):
            left = sorted(signature(a))
            check(left == sorted(signature(b)), "kernel entry mismatch")
            entries += len(left)
        check(entries == 1381, "unexpected HIP entry count")
    return dict(objects=len(new), entries=entries, original_bytes=compact["before"],
                compressed_bytes=compact["bytes"], relocated=proof["relocations"]["relocated"],
                original_hip_sha256=proof["hip"])


def report(evidence):
    scope = evidence / "g01-q2-hc-auto-20261217-r1"
    previous = evidence / "g01-q2-hc-start-20261217-r1"
    prior = bench.report(previous)
    tasks = quality.report(evidence)
    plan, review, record = release(scope, PLAN, tasks["window"])
    proof = read(scope / "proof.json")
    compact = read(scope / "compact.json")
    check(proof["source"] == SOURCE == read(scope / "remote/preflight-bench.stdout")["build_id"]
          and proof["original"] == compact["original"] and sha(scope / "compact.json") == proof["compact"]
          and proof["executor"] == read(previous / "proof.json")["executor"]
          and plan["source_plan"] == bench.PLAN and plan["tokens_sha256"] == prior["tokens_sha256"]
          and plan["model_assets"] == read(previous / "plan.json")["model_assets"],
          "source, corpus or layout changed")
    images = device_proof(previous / "remote/bench", scope / "remote/bench", proof, compact)
    result = bench.replay(scope, plan, review, record, images, automatic=True)
    check(result["frontiers"] == prior["frontiers"] and result["dense_prefill"] == prior["dense_prefill"],
          "frontier or dense path changed")
    result["quality_plan"] = quality.PLAN
    result["control"] = {bench.SELECTOR: "0"}
    result["trial"] = {}
    result["both_pp_orders_improved"] = all(d > 0 for d in result["paired"]["pp"]["paired_pct"])
    return result


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, sort_keys=True))
