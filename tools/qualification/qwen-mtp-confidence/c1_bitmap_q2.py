#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the Q2 comparison on the same production binary as the Q4 bitmap fixture."""
from argparse import ArgumentParser
import json
from pathlib import Path
import sys

import c1_bitmap as bitmap
from c1_attention import release
from report import check, read, sha

RUN = "g01-q2-sparse-dpp-walk8k-20261216-r1"
PLAN = "aa069f3bff74d550dc62da2cee3b8b5dc53ffc2bb83c72fbdb680ffdaa3aaeea"
base = bitmap.base


def protocol(plan, parent, control):
    check(plan["label"] == RUN and plan["source_plan"] == bitmap.PLAN
          and plan["q2_control"] == base.q2.PLAN and plan["orders"] == base.ORDERS
          and plan["qualification"] == base.GATE and not plan["rehearsal"]
          and not plan["future_grant"], "wrong Q2 scope")
    for field in ("tokens_sha256", "model_assets", "reference_plan_sha256", "cpu_limit_mc",
                  "minimum_available_memory_bytes", "time_limit_s", "lease_policy", "leases"):
        check(plan[field] == parent[field] == control[field], "unexpected "+field)
    for field in ("expected_counts", "archived_outputs"):
        check(plan[field] == control[field], "different Q2 reference "+field)
    check(plan["fixture_sha256"] == parent["fixture_sha256"], "changed numeric reference")
    target = json.loads(json.dumps(parent).replace(bitmap.RUN, RUN))
    check(plan["assets"] == {"bench": target["assets"]["bench"]}, "unexpected Q2 binary")
    ordered = [target["work"][0]]
    for step in target["work"][3:]:
        item = json.loads(json.dumps(step).replace("-q4-", "-q2-"))
        args = item["argv"]
        model = args.index("--model")+1
        check(args[model] == plan["model_assets"]["qwen_q4"]["path"], "unrecognized parent")
        args[model] = plan["model_assets"]["qwen_q2"]["path"]
        ordered.append(item)
    check(plan["work"] == ordered and len(ordered) == 21, "changed order, argv or flags")


def original(evidence, plan):
    """Match the Q2 outputs against both historical 8K walks and the automatic Q2 run."""
    root = evidence/base.q2.SCOPE
    control, review, _ = release(root, base.q2.PLAN)
    check(review["exact"], "Q2 control failed")
    tokens = read(root/"remote"/"tokens.json")
    archived = evidence/base.ARCHIVE
    old, _ = base.ref.inventory(archived, base.ref.PRIOR)
    check(plan["reference_plan_sha256"] == base.ref.PRIOR and len(tokens) == 8192
          and plan["tokens_sha256"] == old["tokens_sha256"]
          and plan["model_assets"] == old["model_assets"], "Q2 input changed")
    for mode in base.ORDERS:
        for tag, build in base.ref.ORDER:
            key = f"q2-{mode}-{tag}"
            rev = old["assets"][build]["identity"]["build_id"]
            base.ref.series(archived/"remote", key, rev, tokens, 8192)
            base.walk.jobs(archived/"remote"/(key+".jsonl"), True, plan["archived_outputs"],
                           plan["expected_counts"]["q2-"+mode])
    return control


def report(evidence):
    root = evidence/RUN
    remote = root/"remote"
    numeric = bitmap.report(evidence)
    plan, sealed, window = release(root, PLAN, numeric["window"])
    protocol(plan, read(evidence/bitmap.RUN/"plan.json"), original(evidence, plan))
    check(sha(root/"window.py") == plan["runner_sha256"] and sha(root/"submit.py") == plan["submit_sha256"]
          and sha(root/"offline-review.json") == sha(remote/"review.stdout")
          and sealed["route"] and sealed["exact"] and len(sealed["runs"]) == 16 and len(sealed["traces"]) == 4,
          "missing or altered review")
    check(read(remote/"preflight-bench.stdout") == numeric["build"]["production"], "binary identity")
    tokens = read(remote/"tokens.json")
    modes = {mode: bitmap.compare(remote, plan, tokens, sealed, mode, "q2") for mode in base.ORDERS}
    verdict = all(row["timing_pass"] for row in modes.values())
    check(verdict == sealed["timings_ok"], "aggregate verdict mismatch")
    peak = max(row["peak_cpu_mc"] for row in read(remote/"strong-closure.json")["phases"].values())
    check(peak <= plan["cpu_limit_mc"], "temperature")
    return dict(window=window, build=numeric["build"], numeric_plan=bitmap.PLAN, gate=base.GATE,
                peak_cpu_mc=peak, timing_pass=verdict, tokens_sha256=plan["tokens_sha256"],
                output_ids_checked=len(sealed["runs"])*4*128, modes=modes)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--check-table", type=Path)
    parser.add_argument("--stages", action="store_true")
    parser.add_argument("--table", action="store_true")
    args = parser.parse_args()
    result = report(args.evidence)
    rows = [r.replace("| Bitmap ", "| Q2 bitmap ", 1) for r in bitmap.table(result)]
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in rows:
            check(lines.count(row) == 1, "stale or duplicate row "+row)
    if args.stages:
        bitmap.emit(result, sys.stdout)
    elif args.table:
        print("\n".join(rows))
    else:
        print(json.dumps(result, indent=2))
