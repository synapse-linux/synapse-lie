#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check Q2 first-block task behavior separately from direct benchmark rates."""
import argparse
import json
from pathlib import Path

import c1_ssm_attention as timing
import c1_ssm_frontier as panel
import c1_task_replay as tasks
from c1_attention import release
from report import check, read, sha

PLAN = "21d83cfafe393312d5f0f50581c0fc50b4e267671c6c087dc7f365ea3b9407a0"


def report(evidence):
    run = evidence/"g01-unified-ssm-quality-20261213-r1"
    remote = run/"remote"
    measured = timing.report(evidence)
    plan, sealed, window = release(run, PLAN, measured["window"])
    paths = [evidence/("g01-unified-"+name+"-20261213-r1")/"plan.json"
             for name in ("ssm-frontier-first2k", "ssm-attention", "quad-quality")]
    build = evidence/"g01-unified-ssm-frontier-build-20261213-r1"/"proof.json"
    check([sha(p) for p in paths] == [panel.PLAN, timing.PLAN, tasks.PLAN]
          and plan["parent_plan"] == plan["bench_plan"] == timing.PLAN
          and sha(build) == plan["build_proof_sha256"]
          and sha(remote/"review.stdout") == sha(run/"offline-review.json")
          and sha(Path(tasks.score.__file__)) == plan["grader_sha256"], "quality provenance")
    parent, bench, prior = map(read, paths)
    check(plan["assets"]["driver"]["sha256"] == prior["assets"]["driver"]["sha256"]
          and all(plan[k] == prior[k] for k in ("reference_inputs", "reference_tokens", "fixture_plan"))
          and plan["model_assets"] == parent["model_assets"] and measured["passed"], "wrong controls")
    result = tasks.replay(remote, plan, sealed, window, bench, read(build), panel.SOURCE, baseline=parent)
    check(len(sealed["cases"]) == 6 and len(result["cases"]) == 6, "incomplete coverage")
    result["timing_plan"] = timing.PLAN
    return result


def table(data):
    for label, item in data["cases"].items():
        a, b = item["passes"]
        fields = ["HTTP panel "+label.split("-")[1].upper(), " → ".join(item["arms"]),
                  f"{a}/3", f"{b}/3", f"{len(item['identical_visible'])}/3",
                  f"{len(item['identical_counts'])}/3", ", ".join(item["regressions"]) or "none"]
        yield "| " + " | ".join(fields) + " |"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    data = report(args.evidence)
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in table(data):
            check(lines.count(row) == 1, "stale or duplicate row "+row)
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
