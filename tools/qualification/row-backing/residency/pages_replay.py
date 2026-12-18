#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline verification of the private context probe and the earlier capacity delta."""
import json
from pathlib import Path
import sys

from check_pages import review

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "qwen-mtp-confidence"))
import c1_ple_capacity
from c1_attention import release
from report import check, read, sha

RUN = "g01-q4-context-residency-20261217-r1"
DIGEST = "5afb54c55e066953904dacabba981c316d0e9bc0ea9faabac82dd501325e9c5f"
PREVIOUS = dict(strong_sha256="fbf4f9766d74b4e6d83347cddb52738f79597b213ad70f96dca702d7cb6017f0",
                release_sha256="c56c50899bcec1eef279ca18c1e991f9fc3fdd9f5971df9372736d9263975bb4")


def context_bytes(rows):
    # Qwen3.8 Flash Next Q4 AR. 12 attention layers, two half KV rows,
    # one power-of-two float index and one half key per block plus a guard.
    return 12 * (2 * rows * 1024 + (1 << (rows - 1).bit_length()) * 512
                 + (rows // 4 + 1) * 256)


def audit(evidence):
    root = evidence / RUN
    remote = root / "remote"
    plan, sealed, record = release(root, DIGEST, PREVIOUS)
    check(sha(HERE / "context_pages.c") == plan["source_sha256"]
          and sha(HERE / "check_pages.py") == plan["review_sha256"], "changed probe source")
    check(read(root / "offline-review.json") == sealed == review(remote, DIGEST)
          and sealed["exact"] and not sealed["inference"], "probe mismatch")
    before = read(remote / "admission.json")["storage"]
    after = read(root / "settled.log")
    total = sum(p.stat().st_size for p in remote.iterdir())
    check(total == after["logical_bytes"] <= plan["retention"]["max_run_bytes"]
          and min(before["available_bytes"], after["available_bytes"]) >= 300 << 30
          and before["campaign_bytes"] + total <= 28 << 30
          and not after["profiler_bytes"], "storage mismatch")
    contrast = c1_ple_capacity.audit(evidence)
    delta = context_bytes(262273) - context_bytes(4096)
    check(len(contrast["contrasts"]) == 2 and
          all(c["eligible"] and c["delta_bytes"] == delta for c in contrast["contrasts"]),
          "capacity mismatch")
    return dict(schema="g01.halo.context-pages.v1", receipt=record,
                observation=sealed["observation"], source_sha256=plan["source_sha256"],
                binary_sha256=plan["assets"]["bench"]["sha256"],
                storage=dict(logical_bytes=total, available_bytes=after["available_bytes"],
                             campaign_before=before["campaign_bytes"]),
                historical_ar=dict(plan=contrast["receipt"]["plan_sha256"],
                                   context_262273=context_bytes(262273),
                                   context_4096=context_bytes(4096), delta=delta),
                inference=False, promoted=False)


if __name__ == "__main__":
    print(json.dumps(audit(Path(sys.argv[1])), indent=2))
