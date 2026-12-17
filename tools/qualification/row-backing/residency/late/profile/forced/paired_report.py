#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile released Q4 fixed-token runs. Keep timings and losses disjoint."""
import json
import math
from pathlib import Path
from statistics import median
import subprocess
import sys

from compare_frontiers import check_receipts
from cut_report import image, verified_storage
from forced_review import ORDER, PARENT, review
from frontiers import INPUT, SOURCE, digest, read, require
import quota
from targets import render

PLAN = "7fbe5af697859366629b30a025de550400a397f305798343906289d07dc2cf28"
RELEASE = "3cbb817c97ea04c9ee84db3a148190e0e1fb4d182dcd266d743ec9f417f2c743"


def build(stage, parent, plan):
    proof = read(stage / "proof.json")
    original = read(parent / "proof.json")
    require(digest(stage / "proof.json") == plan["build_receipt_sha256"] and
            digest(parent / "proof.json") == proof["parent"], "build identity")
    for item in plan["immutable"]:
        require(digest(parent / "remote" / Path(item["path"]).name) == item["sha256"], "parent files")
    for name in ("force.c", "targets.py", "targets.h", "force.o", "executor.o"):
        location = Path(__file__).parent if name.endswith((".c", ".py")) else stage
        require(digest(location / name) == proof["forced"][name], name)
    require(proof["forced"]["executor.o"] == original["diagnostic"]["executor.o"] ==
            digest(parent / "executor.o") and digest(Path(__file__).parent.parent / "chunk.h") ==
            original["diagnostic"]["chunk.h"], "executor")
    spec = plan["qualification"]
    require(render(parent / "remote") == (stage / "targets.h").read_text() and
            digest(stage / "targets.h") == spec["targets_sha256"] and
            proof["forced"]["force.c"] == spec["force_sha256"] and INPUT == spec["input_sha256"],
            "pinned continuation")
    bench = stage / "bench"
    require(proof["binary_sha256"] == digest(bench) == digest(stage / "remote/bench") and
            image(bench) == image(parent / "remote/bench") == (proof["bytes"], proof["hip"]),
            "device code")
    dis = subprocess.check_output(["objdump", "-d", "--disassemble=lie_inference_run", str(bench)])
    require(any(b"call" in line and b"<__wrap_lie_sequence_decode>" in line for line in dis.splitlines()),
            "missing core intervention")
    return dict(base=proof["base"], binary=proof["binary_sha256"], hip=proof["hip"],
                hip_bytes=proof["bytes"], build_receipt=plan["build_receipt_sha256"],
                wrapper=spec["force_sha256"], targets_header=spec["targets_sha256"])


def events(lines, label):
    return [json.loads(line.split(" ", 1)[1]) for line in lines if line.startswith(label + " ")]


def timing(row, lines):
    calls = events(lines, "G01_TG")
    graph = events(lines, "G01_GRAPH")
    require(len(calls) == len(graph) == row["calls"] == 128, "decode count")
    for i, (call, sample) in enumerate(zip(calls, graph, strict=True)):
        require(call[:2] == [i, 1] and call[3] > call[2] and
                (i == 0 or calls[i-1][3] <= call[2]) and
                sample[:4] == [i, 10240+i, 1, 1], "decode sequence")
    pages = events(lines, "G01_PREFILL_PAGES")
    tickets = [item for item in events(lines, "G01_WALK") if item[1] == 32768]
    require(len(pages) == len(tickets) == 5, "prompt tickets")
    for i, (page, ticket) in enumerate(zip(pages, tickets, strict=True)):
        require(page[0] == ticket[0] == i+1 and ticket[4] <= page[1] <= page[2] <=
                ticket[5] <= ticket[6] < calls[0][2] and ticket[-2:] == [0, 0] and
                0 <= page[4] <= page[3], "prompt survey")
    tail = calls[0][2] - tickets[-1][6]
    require(0 < tail < row["pp_ns"], "prompt tail")
    return dict(**row, pp_tps=10240e9/row["pp_ns"], tg_tps=128e9/row["tg_ns"],
                survey_missing_pages=sum(p[4] for p in pages),
                survey_ns=sum(p[2]-p[1] for p in pages),
                observed_wait_ns=sum(max(0, t[5]-t[7]) if t[7] else 0 for t in tickets),
                last_ticket_collected_to_first_decode_ns=tail)


def contrasts(runs):
    comparisons = {}
    for phase in ("pp", "tg"):
        pairs = [(runs[f"fixed-base-{suffix}"][phase+"_tps"],
                  runs[f"fixed-trial-{suffix}"][phase+"_tps"]) for suffix in ("a", "b")]
        delta = [100*(t/b-1) for b, t in pairs]
        comparisons[phase] = dict(paired_change_pct=delta, faster_in_both=all(x > 0 for x in delta),
                                  base_median_tps=median(b for b, _ in pairs),
                                  trial_median_tps=median(t for _, t in pairs))
    return comparisons


def report(evidence, validation):
    stage, parent = evidence / quota.LABEL, evidence / PARENT
    root = stage / "remote"
    receipt = check_receipts(stage, PLAN, ORDER)
    require(receipt["release"] == RELEASE, "unexpected release")
    for action in ("copies", "recopy", "retained-copies", "preview", "settle", "verify-remote", "settled"):
        require((stage / (action + ".exit")).read_text().strip() == "0", action)
    plan = read(stage / "plan.json")
    proof = build(stage, parent, plan)
    require(plan["retention"]["keep"] == list(quota.KEEP), "keep set")
    inventory = verified_storage(stage, quota, {f.name for f in root.iterdir()} - set(quota.KEEP))
    replay = review(root, parent / "remote", PLAN)
    require(replay == read(root / "review.stdout"), "review replay")
    prior = read(validation / "g01-halo-q4-10k-scores-2026-12-17.json")
    require(prior["source_plan"] == SOURCE and prior["input_sha256"] == INPUT, "reference")
    runs, scores, losses = {}, {}, {}
    for name, row in replay.items():
        lines = (root / (name + ".stderr")).read_text().splitlines()
        if name.startswith("fixed-"):
            runs[name] = timing(row, lines)
        else:
            arm = name.split("-")[1]
            require(prior["runs"][arm + "-a"]["logits_sha256"][0] == row["first_logits"],
                    "first raw logits")
            scores[arm] = row
            losses[arm] = [item[6] for item in events(lines, "G01_LOSS")]
    diff = [t-b for t, b in zip(losses["trial"], losses["base"], strict=True)]
    scores.update(trial_minus_base_mean_nats=math.fsum(diff)/len(diff),
                  trial_lower=sum(v < 0 for v in diff), trial_higher=sum(v > 0 for v in diff))
    return dict(schema="g01.q4.fixed.v1", label=quota.LABEL, release=receipt, storage=inventory,
                build=proof, parent_plan=SOURCE, input_sha256=INPUT, physical_file=plan["tokens_sha256"],
                model_header=plan["model_assets"]["qwen_q4"]["header_sha256"],
                promoted=False, task_quality=False, protocol="C1 AR fresh 10240, fixed next 128 IDs",
                runs=runs, phase_comparison=contrasts(runs), separate_scores=scores)


if __name__ == "__main__":
    print(json.dumps(report(*map(Path, sys.argv[1:])), indent=2, sort_keys=True, allow_nan=False))
