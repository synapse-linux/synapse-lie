#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile Q4 first-use and repeated AR timing with key selection and process I/O."""
import argparse
import json
from pathlib import Path
from statistics import median

import c1_ar_key_auto as integrated
import c1_ar_key_target as target
import c1_ar_native as native
from c1_attention import release
from gdn_baseline import image
from report import check, read, sha


PLAN = "050055abca3486c9385104de39f703f53c63cf4746bd82ea97e74ae1032e5e92"
LABEL = "g01-q4-ar-key-target-20261217-r1"


def io_summary(bounds):
    """Bounds cover process reads. A nonzero ceiling alone cannot place a read in prefill."""
    check(len(bounds) == 4, "expected one warmup and three measured turns")
    for row in bounds:
        check(0 <= row["pre_token_read_floor"] <= row["turn_read_ceiling"], "bad read bounds")
    return dict(first_floor=bounds[0]["pre_token_read_floor"],
                first_ceiling=bounds[0]["turn_read_ceiling"],
                measured_nonzero=sum(row["turn_read_ceiling"] > 0 for row in bounds[1:]),
                measured_floor=sum(row["pre_token_read_floor"] for row in bounds[1:]),
                measured_ceiling=sum(row["turn_read_ceiling"] for row in bounds[1:]))


def pairs(runs):
    """Preserve both phases of each turn together when computing their sum."""
    rows = []
    for suffix in "abcd":
        arms = [runs[f"timing-q4-ar-{arm}-{suffix}"]["ns"] for arm in ("base", "trial")]
        check(all(len(x) == 4 and all(len(t) == 2 and min(t) > 0 for t in x) for x in arms),
              "incomplete AR process")
        rows.append(dict(first_pp=[2048e9 / a[0][0] for a in arms],
                         measured_ms=[median(sum(t) for t in a[1:]) / 1e6 for a in arms]))
    return rows


def report(evidence):
    root = evidence / LABEL
    remote = root / "remote"
    prior, _, predecessor = release(evidence / "g01-q2-ar-key-auto-20261217-r1", integrated.PLAN)
    control, _, _ = release(evidence / "g01-ar-key-native-20261217-r1", native.PLAN)
    plan, review, record = release(root, PLAN, predecessor)
    proof = read(root / "proof.json")
    check(plan["source_plan"] == integrated.PLAN and plan["q4_control_plan"] == native.PLAN
          and plan["build_receipt_sha256"] == prior["build_receipt_sha256"] == sha(root / "proof.json")
          and proof["provider_source"] == proof["source"] == integrated.SOURCE
          and sha(root / "probe.c") == proof["sha256"]["probe"]
          and proof["sha256"]["bench"] == prior["assets"]["bench"]["sha256"] == sha(remote / "bench")
          and proof["hip"][1] == image(remote / "bench", expected_size=proof["hip"][0]),
          "unmatched integrated Q4 controls")
    # Q2's numerical reference is inapplicable. Require exact agreement between
    # Q4 AR arms and independently check the Q4 IDs and counters from the earlier run.
    result = target.replay(remote, plan, review, record, control, None, integrated.SOURCE, model="q4")
    result["control_plan"] = native.PLAN
    return with_process_data(result, remote, proof, review)


def with_process_data(result, remote, proof, review):
    """Keep the same process-level accounting for the override and automatic builds."""
    result.update(hip=proof["hip"], hc=review["hc"],
                  pairs=pairs(result["runs"]), storage=read(remote / "storage.json")["method"])
    reads = {}
    for key, bounds in result["io_bounds"].items():
        status = read(remote / (key + "-exit.json"))
        row = io_summary(bounds)
        for side in ("resident_before", "resident_after"):
            pages = status[side]["bytes"]
            check(set(pages) == {"model", "backing"} and min(pages.values()) >= 0, "missing residency")
            row[side] = pages
        reads[key] = row
    result["reads"] = reads
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(report(parser.parse_args().evidence), indent=2, sort_keys=True, allow_nan=False))
