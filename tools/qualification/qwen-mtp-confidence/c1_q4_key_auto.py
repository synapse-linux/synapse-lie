#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify automatic Q4 AR prefetch against the explicit selection on the previous build."""
import argparse
import json
from pathlib import Path
import runpy

import c1_ar_key_target as timing
import c1_q4_key_quality as quality
import c1_q4_key_target as target
from c1_attention import release
from c1_hc_quality import CCOB, CLANG
from gdn_baseline import image
from report import check, read, sha

PLAN = "7eedab9b81c1e899bdf3d8f97160ace7b49ca8dfa7ccc3e294d493b9c5ecee9e"
SOURCE = "c3e7edde69f5516dd0bd749eff00e655bd50897d"
LABEL = "g01-q4-ar-key-auto-20261217-r1"
SHARED = Path(__file__).resolve().parents[1] / "row-backing/residency/late/profile/integrated/shared"


def compare_results(current, previous):
    """Check all three exact captures, including the predictor's own typed sections."""
    for field in ("process_order", "tokens_sha256", "dense_prefill", "frontiers", "hc"):
        check(current[field] == previous[field], "Q4 automatic run differs in " + field)


def report(evidence):
    root = evidence / LABEL
    remote = root / "remote"
    base = evidence / target.LABEL
    previous = target.report(evidence)
    http = quality.report(evidence)
    plan, review, record = release(root, PLAN, http["window"])
    proof = read(root / "proof.json")
    check(plan["source_plan"] == target.PLAN and http["bench_plan"] == target.PLAN
          and proof["source"] == proof["provider_source"] == SOURCE
          and sha(root / "proof.json") == plan["build_receipt_sha256"]
          and proof["identity"] == plan["assets"]["bench"]["identity"]
          and proof["sha256"]["probe"] == sha(root / "probe.c") == sha(base / "probe.c")
          and proof["sha256"]["bench"] == sha(remote / "bench")
          and proof["hip"][1] == image(remote / "bench", expected_size=proof["hip"][0]),
          "unmatched Q4 input, observer or HIP payload")
    compare = runpy.run_path(str(SHARED / "device.py"))["compare_device"]
    objects = compare(base / "remote/bench", remote / "bench")
    result = timing.replay(remote, plan, review, record, read(base / "plan.json"), None,
                           SOURCE, automatic=True, model="q4")
    target.with_process_data(result, remote, proof, review)
    compare_results(result, previous)
    # The archived runner wrote a fixed label even when staging a native binary.
    payload = (remote / "bench").read_bytes()
    check(result["storage"] == "CCOB" and payload.count(CLANG) == 47 and CCOB not in payload,
          "unexpected bundle type or archived stage label")
    result["reported_storage"] = result["storage"]
    result["storage"] = "native"
    result.update(native_sha256=proof["sha256"]["native"], http_predecessor=quality.PLAN,
                  selector="ordinary override versus automatic", matched_device_objects=len(objects))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(report(parser.parse_args().evidence), indent=2, sort_keys=True, allow_nan=False))
