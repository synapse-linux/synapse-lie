#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify short Q2 AR on the integrated build against the frozen explicit controls."""
import argparse
import json
from pathlib import Path

import c1_ar_key_target as target
from c1_ar_key_quality import PLAN as HTTP_PLAN
from c1_attention import release
from gdn_baseline import image
from report import check, read, sha

PLAN = "ff71685ba9f717c0b55942b039b9162264c3aadac00e8407e2afbbda3da64876"
SOURCE = "3cd7e3c8fece01840ebb1863784b1434a4f5f33f"


def report(evidence):
    root = evidence / "g01-q2-ar-key-auto-20261217-r1"
    remote = root / "remote"
    prior, previous, _ = release(evidence / "g01-q2-ar-key-target-20261217-r1", target.PLAN)
    _, _, predecessor = release(evidence / "g01-q2-ar-key-quality-20261217-r1", HTTP_PLAN)
    plan, review, record = release(root, PLAN, predecessor)
    proof = read(root / "proof.json")
    check(plan["source_plan"] == target.PLAN and sha(root / "proof.json") == plan["build_receipt_sha256"]
          and proof["source"] == proof["provider_source"] == SOURCE
          and proof["identity"] == plan["assets"]["bench"]["identity"]
          and proof["sha256"]["probe"] == sha(root / "probe.c")
          and proof["sha256"]["bench"] == sha(remote / "bench")
          and proof["hip"][1] == image(remote / "bench", expected_size=proof["hip"][0]),
          "wrong client, observer or HIP payload")
    expected = previous["frontier"]
    check(expected["ar-base"] == expected["ar-trial"], "AR control disagrees with explicit prefetch")
    reference = {"ar-base": expected["ar-base"], "mtp-trial": expected["mtp-base"]}
    result = target.replay(remote, plan, review, record, prior, reference, SOURCE, automatic=True)
    result.update(hip=proof["hip"], native_sha256=proof["sha256"]["native"],
                  selector="ordinary override versus automatic", http_predecessor=HTTP_PLAN)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(report(parser.parse_args().evidence), indent=2, sort_keys=True, allow_nan=False))
