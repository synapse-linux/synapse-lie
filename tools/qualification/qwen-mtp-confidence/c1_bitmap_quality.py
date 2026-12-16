#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay extended Q2 HTTP tasks at the three automatic sparse frontiers."""
import argparse
import json
from pathlib import Path

import c1_bitmap_auto as timing
import c1_ssm_auto_quality as short
import c1_task_replay as tasks
from c1_attention import release
from report import check, read, sha

PLAN = "e4cbdcf5a5a07ab053d03d0ceabac5e2b255b9f26f761c916dd7c89dc5bcdfb8"
SCOPE = "g01-q2-sparse-dpp-auto-quality-20261216-r1"
COUNTS = dict(exact_recall=8811, structured_math=8822, typed_tool=9129)
ORDER = ["preflight-server", "quality-q2-ar-control", "quality-q2-ar-auto",
         "quality-q2-mtp-auto", "quality-q2-mtp-control"]


def verify_environment(bench, step, mode, arm):
    """The control differs from the automatic build only in the bitmap override."""
    src, = [s for s in bench["work"] if s["name"] == f"timing-q2-{mode}-current-a"]
    env = src["env"].copy()
    check(env.pop("LIE_BENCH_FORCE_SNAPSHOT") == "1" and timing.bitmap.SWITCH not in env,
          "unexpected benchmark control")
    check(arm in ("control", "auto"), "unknown arm")
    if arm == "control":
        env[timing.bitmap.SWITCH] = "0"
    check(step["env"] == env, "unexpected server override")


def report(evidence):
    root, previous = evidence/SCOPE, evidence/short.SCOPE
    remote = root/"remote"
    measured = timing.report(evidence)
    plan, sealed, window = release(root, PLAN, measured["window"])
    check(measured["timing_pass"] and not plan["rehearsal"] and plan["label"] == SCOPE
          and plan["parent_plan"] == plan["bench_plan"] == timing.PLAN
          and plan["reference_quality_plan"] == plan["fixture_plan"] == short.PLAN,
          "comparison identity")
    old = read(previous/"plan.json")
    driver = "serve-staggered.py"
    check(sha(previous/"plan.json") == short.PLAN and
          sha(previous/driver) == old["assets"]["driver"]["sha256"] and
          (remote/driver).read_bytes() == (previous/driver).read_bytes().replace(b"range(130)", b"range(370)")
          and plan["reference_tokens"] == COUNTS, "task extension drift")
    for key in ("model_assets", "tokens_sha256", "grader_sha256", "cpu_limit_mc", "time_limit_s"):
        check(plan[key] == old[key], "quality protocol changed " + key)
    check(sha(remote/"review.stdout") == sha(root/"offline-review.json") and
          sha(root/"window.py") == plan["runner_sha256"] and
          sha(Path(tasks.score.__file__)) == plan["grader_sha256"] and
          sha(evidence/timing.BUILD/"proof.json") == plan["build_proof_sha256"], "quality provenance")
    proof = measured["build"]
    check(read(remote/"preflight-server.stdout") == proof["binaries"]["server"]["identity"]
          == plan["assets"]["server"]["identity"], "server build")
    check([s["name"] for s in plan["work"]] == ORDER and set(sealed["cases"]) == set(ORDER[1:]),
          "quality order or task coverage")
    bench = read(evidence/timing.RUN/"plan.json")

    def verify_step(step, label, arm):
        verify_environment(bench, step, label.split("-")[1], arm)

    data = tasks.replay_cases(remote, plan, sealed, window, bench, proof, timing.SOURCE,
                              ("q2-ar", "q2-mtp"), ("control", "auto"), verify_step, full_chunks=4)
    data["timing_plan"] = timing.PLAN
    data["matched"] = all(set(c[key]) == set(tasks.TASKS) for c in data["cases"].values()
                          for key in ("identical_visible", "identical_counts"))
    return data


def table(data):
    for task in tasks.TASKS:
        parts = [task, f"{data['physical'][task]:,}"]
        for label in ("q2-ar", "q2-mtp"):
            case = data["cases"][label]
            parts.append(" / ".join("pass" if case[k][task]["ok"] else "fail" for k in ("control", "candidate")))
            parts.append("yes" if all(task in case[k] for k in ("identical_visible", "identical_counts")) else "no")
        yield "| " + " | ".join(parts) + " |"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    data = report(args.evidence)
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in table(data):
            check(lines.count(row) == 1, "stale or duplicate row " + row)
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
    check(data["passed"] and data["matched"], "HTTP task or comparison failure")
