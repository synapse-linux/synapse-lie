#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the matching original Q4 AR binaries through 32K."""
import argparse
from bisect import bisect_left
from hashlib import sha256
import json
from pathlib import Path
import runpy

from c1_attention import release, retired_inventory
from c1_integrated_walk import CAMPAIGNS
from c1_q2_ar_order import depth_bands, report as q2_report
from c1_q4_order import compare, page_report
from report import check, read, sha


NAME = "g01-q4-original-ar-order32k-20261218-r1"
PLAN = "91c78c18b2429e6011095328a40ac8ee251eeb7963a3d7b12a3530791acd6602"
FRONTIERS = tuple(range(2048, 32769, 2048))
BANDS = ((2048, 8192), (10240, 16384), (18432, 32768))
BACKING_RUNS = {
    16: ("g01-q4-sealed-backing16k-20261218-r1",
         "de9cee870daaeec4ff4272136bb2d059968c98042d263272b8cc53f1f7f14101"),
    32: ("g01-q4-sealed-backing32k-20261218-r1",
         "75c0181ccee294c739168f5245686c956ec6db2c7389d65931434e71844b46a8"),
    256: ("g01-q4-sealed-backing-ar256k-20261218-r2",
          "16b08c87f0de238bd9d7eb1857f4ccfd47e713ded4d21845f6775556e4329c82"),
}


def report(evidence):
    scope = evidence / NAME
    earlier = evidence / "g01-unified-halo-walk8k-20261212-r1"
    recent = evidence / CAMPAIGNS["q4"][0]
    predecessor = q2_report(evidence)["window"]
    plan, review, record = release(
        scope, PLAN, predecessor,
        retained_assets={"a": earlier/"bench-candidate", "b": recent/"bench"})
    check(sha(scope/"review.py") == plan["review_sha256"], "local replay changed")
    replay = runpy.run_path(str(scope/"review.py"))["review"](scope/"remote", PLAN)
    check(replay == review, "independent replay differs")
    recent_plan, _, _ = release(recent, CAMPAIGNS["q4"][1])
    check(plan["tokens_sha256"] == recent_plan["tokens_sha256"] and
          plan["expected"] == recent_plan["expected"]["q4-ar"][:len(FRONTIERS)], "prior Q4 witness drift")
    names = [entry["name"] for entry in plan["work"][2:]]
    check(len(names) == 4 and set(names) == set(review["cases"]), "trial set mismatch")
    trials = [review["cases"][name] for name in names]
    return dict(
        window=record, corpus_sha256=plan["tokens_sha256"],
        input_frontiers=FRONTIERS, context_capacity=262273, output_tokens=128, outputs_matching=64,
        binaries={arm: {"sha256": data["sha256"], "build": data["identity"]["build_id"],
                        "source_plan": data["source_plan"]} for arm, data in plan["assets"].items()},
        bands=depth_bands(trials, BANDS), **compare(trials, "abba", FRONTIERS))


def prefill_pages(evidence):
    """Replay the retained observer at the 8K→10K boundary."""
    parent = report(evidence)
    probe = evidence / "g01-q4-original-ar-ple-20261218-r1"
    failed = evidence / "g01-q4-original-ple16k-20261218-r1"
    failed_digest = "14793af4c4553b3524bdf7fd6d56d73b87533d6c764feecc53d4bcee27f0f6f6"
    failed_plan, failure, failed_window = retired_inventory(
        failed, failed_digest, parent["window"], retained_assets={"bench": probe/"bench"})
    case = "observe-q4-ar-16k"
    raw = [json.loads(line) for line in (failed/"remote"/(case+".jsonl")).read_bytes().splitlines()]
    early = [sha256(json.dumps(e["output_ids"], separators=(",", ":")).encode()).hexdigest()
             for e in raw if e["event"] == "job"]
    check(failure == "Phase failed: "+case
          and read(failed/"remote"/(case+"-exit.json"))["actual_exit_code"] == -6
          and early == failed_plan["expected"][:4]
          and [e["point"] for e in raw if e["event"] == "walk_point"] == list(range(4)),
          "unexpected first observer failure")
    scope = evidence / "g01-q4-original-ple16k-20261218-r2"
    build = evidence / "g01-q4-original-ple16k-build-20261218-r2"
    digest = "3ff6d9f57c36a9a6c770309f4343a1b9e269c8372759e733a9ed7227b7152d3c"
    plan, review, record = release(scope, digest, failed_window)
    check(sha(scope/"review.py") == plan["review_sha256"], "local observer reviewer changed")
    replay = runpy.run_path(str(scope/"review.py"))["review"](scope/"remote", digest)
    earlier = page_report(evidence)
    proof = read(build/"proof.json")
    check(replay == review and replay["exact"]
          and sha(build/"proof.json") == plan["build_proof_sha256"]
          and proof["frontier_capacity"] == 10
          and proof["image"] == earlier["hip_image"]
          and proof["production"] == earlier["original_binary"]
          and proof["observed"] == plan["assets"]["bench"]["sha256"]
          and failed_plan["expected"] == plan["expected"]
          and parent["corpus_sha256"] == plan["tokens_sha256"]
          and earlier["corpus_sha256"] == plan["tokens_sha256"], "different observer run")
    rows = [dict(frontier=i*2048, **row)
            for i, row in enumerate(review["runs"]["observe-q4-ar-16k"], 1)]
    check(len(rows) == 8 and all(
        r["pp_ns"] == r["wait_ns"] + r["pp_outside_wait_ns"] for r in rows), "invalid split clocks")
    a, b = rows[3:5]
    delta = {key: b[key]-a[key] for key in ("pp_ns", "wait_ns", "pp_outside_wait_ns")}
    check(delta["pp_ns"] == delta["wait_ns"] + delta["pp_outside_wait_ns"], "wrong boundary delta")
    return dict(
        window=record, comparison_window=parent["window"], failed_observer=failed_window,
        early_observer=earlier["window"], observer_binary=proof["observed"], hip_image=earlier["hip_image"],
        corpus_sha256=plan["tokens_sha256"], diagnostic=True, rows=rows, boundary_delta_ns=delta)


def read_bounds(remote, name, last_frontier, suffix=".jsonl"):
    """Bracket process read_bytes at offsets in the file polled by the runner."""
    status = read(remote / (name + "-exit.json"))
    samples = [*status["io_samples"], status["final_io"]]
    positions = [sample[1] for sample in samples]
    counters = [sample[2] for sample in samples]
    check(positions == sorted(positions) and counters == sorted(counters), "non-monotonic I/O samples")
    ready_offset = end_offset = 0
    with (remote / (name + suffix)).open("rb") as stream:
        for line in stream:
            if not line.startswith((b'{"event":"core_ready",', b'{"event":"walk_point",')):
                continue
            row = json.loads(line)
            if row["event"] == "core_ready":
                check(ready_offset == 0, "multiple ready events")
                ready_offset = stream.tell()
            if row["event"] == "walk_point" and row["prompt_tokens"] == last_frontier:
                check(end_offset == 0, "multiple final point events")
                end_offset = stream.tell()
    check(0 < ready_offset < end_offset <= positions[-1], "I/O samples do not enclose the walk")
    start = bisect_left(positions, ready_offset)
    end = bisect_left(positions, end_offset)
    check(0 < start < end, "unresolved I/O boundaries")
    return dict(minimum=max(0, counters[end - 1] - counters[start]),
                maximum=counters[end] - counters[start - 1])


def sealed_backing(evidence, depth=16):
    """Verify the same-binary comparison of original and sealed PLE rows."""
    observer = prefill_pages(evidence)
    predecessor = observer["window"]
    for prior_depth in (16, 32):
        if prior_depth < depth:
            name, digest = BACKING_RUNS[prior_depth]
            _, _, predecessor = release(evidence / name, digest, predecessor)
    name, digest = BACKING_RUNS[depth]
    scope = evidence / name
    plan, review, record = release(scope, digest, predecessor)
    check(sha(scope / "review.py") == plan["review_sha256"], "local reviewer changed")
    replay = runpy.run_path(str(scope / "review.py"))["review"](scope / "remote", digest)
    proof = read(scope / "proof.json")
    wrapper = Path(__file__).resolve().parents[1] / "row-backing" / "reuse-only.c"
    check(replay == review and proof["wrappers"] == ["lie_backing_open"]
          and sha(scope / "proof.json") == plan["build_proof_sha256"]
          and sha(scope / "bench") == proof["observed"] == plan["assets"]["bench"]["sha256"]
          and sha(scope / "reuse-only.c") == proof["source"] == sha(wrapper)
          and proof["image"] == observer["hip_image"]
          and proof["production"] == page_report(evidence)["original_binary"]
          and plan["native_control_sha256"] == observer["comparison_window"]["plan_sha256"]
          and plan["tokens_sha256"] == observer["corpus_sha256"], "unexpected replay or build")
    names = [entry["name"] for entry in plan["work"][1:]]
    case = {step["name"]: step for step in plan["work"][1:]}
    check(len(names) == 4 and set(names) == set(review["cases"]), "trial set mismatch")
    for pair in review["pairs"]:
        a = case[pair["original"]]
        b = case[pair["backing"]]
        # The final argument is the private receipt name for each run.
        check(a["argv"][:-1] == b["argv"][:-1] and a["argv"][-2] == "--output"
              and b["env"] == dict(a["env"], XDG_CACHE_HOME="/home/paperboy/.cache")
              and a["timeout_s"] == b["timeout_s"], "more than storage differed")
    trials = [review["cases"][name] for name in names]
    frontiers = tuple(range(2048, depth * 1024 + 1, 2048))
    bands = BANDS[:2] if depth == 16 else BANDS
    output = ".jsonl"
    if depth == 256:
        oracle_name, oracle_digest = CAMPAIGNS["q4"]
        oracle, _, _ = release(evidence / oracle_name, oracle_digest)
        check(plan["oracle_plan_sha256"] == oracle_digest
              and plan["expected"] == oracle["expected"]["q4-ar"]
              and plan["tokens_sha256"] == oracle["tokens_sha256"]
              and all(step["argv"][-1] == "-" for step in case.values()), "wrong 256K oracle or output")
        bands = plan["gates"]["guard_bands"]
        output = ".stdout"
    metrics = compare(trials, "abba", frontiers)
    for name, trial, raw in zip(names, metrics["trials"], trials, strict=True):
        trial["resident_backing_before"] = raw["resident_before"]["backing"]
        trial["resident_backing_after"] = raw["resident_after"]["backing"]
        trial["read_bytes_during_walk"] = read_bounds(scope / "remote", name, frontiers[-1], output)
        if depth == 256:
            trial["raw_bytes"] = raw["raw_bytes"]
            trial["snapshot_capture_ns"] = sum(row["capture_ns"] for row in raw["rows"])
            trial["snapshot_restore_ns"] = sum(row["restore_ns"] for row in raw["rows"])
    post = read(scope / "post-release.json")
    return dict(window=record, comparison_window=predecessor, registry_sha256=post["registry_sha256"],
                base=plan["source"], binary=proof["observed"], hip_image=proof["image"], mode="ar",
                corpus_sha256=plan["tokens_sha256"], input_frontiers=frontiers, output_tokens=128,
                context_capacity=262273, outputs_matching=sum(len(s["rows"]) for s in trials),
                gates=plan["gates"], passed_screen=review["passed_screen"], measured_pairs=review["pairs"],
                bands=depth_bands(trials, bands), **metrics)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    option = cli.add_mutually_exclusive_group()
    option.add_argument("--pages", action="store_true", help="replay the separate observer scope")
    option.add_argument("--sealed-backing", nargs="?", type=int, const=16, choices=(16, 32, 256),
                        help="replay the Q4 storage comparison through 16K, 32K or 256K")
    args = cli.parse_args()
    if args.sealed_backing:
        result = sealed_backing(args.evidence, args.sealed_backing)
    elif args.pages:
        result = prefill_pages(args.evidence)
    else:
        result = report(args.evidence)
    print(json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
