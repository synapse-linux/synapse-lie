#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Verify automatic native Q2 GDN against the forced and split witnesses."""
import argparse
import json
from pathlib import Path

import c1_gdn_native as native
import c1_gdn_native_quality as tasks
from c1_attention import release
from report import check, read, sha

BUILD = "g01-unified-gdn-native-build-20261216-r1"
SOURCE = "261df4eb9a0f69c6b2ebb8d7e5ba7bfaad3a7e3c"
SCOPE = "g01-unified-gdn-q2-automatic-20261216-r1"
PLAN = "b3b91d6f0ba6c4967726a7af1f62425a20789f842451b5ba25b0649dbd7cdbf3"
QUALITY_SCOPE = "g01-unified-gdn-q2-automatic-quality-20261216-r1"
QUALITY_PLAN = "a0a2d91888ed9b14ec9a756ee578204347978d9248cfcccd7b2b58f2af9720b5"


def verify_traces(current, previous):
    for arm in native.ARMS:
        before, after = previous["traces"][arm], current["traces"][arm]
        check(all(before[k] == after[k] for k in
                  ("calls", "signature", "surrounding_signature", "prefill_dispatches")),
              "selected GDN trace differs from reference " + arm)


def report(evidence):
    root = evidence / SCOPE
    remote = root / "remote"
    prior = tasks.report(evidence)
    check(prior["qualified"], "native HTTP controls")
    plan, sealed, window = release(root, PLAN, prior["window"])
    original = evidence / native.SCOPE
    before = read(original / "plan.json")
    check(sha(original / "plan.json") == native.PLAN and plan["parent_plan"] == tasks.PLAN
          and plan["label"] == SCOPE and not plan["rehearsal"] and len(plan["work"]) == 21
          and sha(root / "window.py") == plan["runner_sha256"]
          and sha(root / "offline-review.json") == sha(remote / "review.stdout")
          and plan["review_sha256"] == before["review_sha256"], "automatic comparison provenance")
    for k in ("archived_outputs", "expected_counts", "model_assets", "qualification", "tokens_sha256",
              "token_count", "cpu_limit_mc", "time_limit_s", "reference_plan_sha256"):
        check(plan[k] == before[k], "control drift " + k)
    proof_file = evidence / BUILD / "proof.json"
    proof = read(proof_file)
    bench = proof["binaries"]["bench"]
    check(sha(proof_file) == plan["isa_receipt_sha256"] and proof["build"] == SOURCE
          and proof["prior"] == before["assets"]["bench"]["sha256"]
          and proof["audit"]["images"] == proof["audit"]["identical_allocated"][".text"] == 47
          and all(bench[k] == plan["assets"]["bench"][k] for k in ("sha256", "bytes", "identity"))
          and read(remote / "preflight-bench.stdout") == bench["identity"], "automatic build")
    peak = max(p["peak_cpu_mc"] for p in read(remote / "strong-closure.json")["phases"].values())
    check(peak <= plan["cpu_limit_mc"] == 100000, "thermal limit")
    reference = native.report(evidence)
    tokens = read(remote / "tokens.json")
    cases = {}
    for label, previous in reference["cases"].items():
        cell = native.compare(remote, plan, sealed["workloads"][label], tokens, label,
                              source=SOURCE, automatic=True)
        verify_traces(cell, previous)
        cases[label] = cell
    check(all(c["passed"] for c in cases.values()) == sealed["qualified"], "joint decision")
    return dict(cases=cases, gate=plan["qualification"], passed=sealed["qualified"],
                window=window, peak_cpu_mc=peak, source=SOURCE, binary=bench["sha256"],
                reference_plan=native.PLAN, matched_traces=len(cases)*len(native.ARMS),
                tokens_sha256=plan["tokens_sha256"], output_ids=reference["output_ids"])


def table(data):
    rows = tasks.table if "timing_plan" in data else native.table
    for row in rows(data):
        yield row.replace("| Native ", "| Automatic ")


def quality(evidence, measured):
    result = tasks.replay(evidence, measured, QUALITY_SCOPE, QUALITY_PLAN, SCOPE, PLAN,
                          BUILD, SOURCE, automatic=True)
    previous = tasks.report(evidence)
    check(result["physical"] == previous["physical"] and result["inputs"] == previous["inputs"],
          "HTTP prompt drift")
    for mode, cell in result["cases"].items():
        for key in ("control", "candidate"):
            check(cell[key] == previous["cases"][mode][key],
                  f"HTTP result differs from the original {mode} {key}")
    result["reference_quality"] = tasks.PLAN
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--check-table", type=Path)
    parser.add_argument("--quality", action="store_true")
    args = parser.parse_args()
    data = report(args.evidence)
    if args.quality:
        data = quality(args.evidence, data)
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in table(data):
            check(lines.count(row) == 1, "stale or duplicate row " + row)
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
    check(data["qualified" if args.quality else "passed"], "automatic GDN gate failed")
