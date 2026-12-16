#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the three first-chunk HTTP fixtures on both native Q2 GDN routes."""
import argparse
import json
from pathlib import Path

import c1_gdn_native as native
import c1_ssm_auto as timing
import c1_ssm_auto_quality as prior
import c1_task_replay as tasks
from c1_attention import release
from report import check, read, sha

PLAN = "d3250e3ee312947b650b44e36b053baeef6340e6b6f5f56e4edba920381f08fa"
SCOPE = "g01-unified-gdn-q2-native-quality-20261216-r1"


def verify_step(step, label, arm, bench, *, automatic=False):
    same, = [w for w in bench["work"] if w["name"] == f"timing-{label}-{arm}-a"]
    expected = native.arm_env(arm, automatic)
    check(step["env"] == same["env"] == expected, "GDN override drift")


def report(evidence):
    measured = native.report(evidence)
    return replay(evidence, measured, SCOPE, PLAN, native.SCOPE, native.PLAN, timing.BUILD,
                  timing.SOURCE, automatic=False)


def replay(evidence, measured, scope, signature, bench_scope, bench_plan, build, source,
           *, automatic):
    root, previous = evidence/scope, evidence/prior.SCOPE
    remote = root/"remote"
    plan, sealed, window = release(root, signature, measured["window"])
    check(not plan["rehearsal"] and plan["label"] == scope
          and plan["parent_plan"] == plan["bench_plan"] == bench_plan
          and plan["reference_quality_plan"] == prior.PLAN, "comparison identity")
    old = read(previous/"plan.json")
    for k in ("model_assets", "fixture_plan", "reference_inputs", "reference_tokens",
              "tokens_sha256", "grader_sha256", "cpu_limit_mc", "time_limit_s"):
        check(plan[k] == old[k], "quality protocol changed " + k)
    driver = (previous/"serve-staggered.py").read_text()
    expected = driver.replace("'--context','262273','--rope-scaling','yarn2'", "'--context','4096'")
    check(driver != expected and expected == (remote/"serve-staggered.py").read_text() and
          sha(remote/"review.stdout") == sha(root/"offline-review.json") and
          sha(root/"window.py") == plan["runner_sha256"] and
          sha(Path(tasks.score.__file__)) == plan["grader_sha256"] and
          sha(evidence/build/"proof.json") == plan["build_proof_sha256"], "quality provenance")
    proof = read(evidence/build/"proof.json")
    check(read(remote/"preflight-server.stdout") == proof["binaries"]["server"]["identity"]
          == plan["assets"]["server"]["identity"], "server build")
    names = ["quality-q2-" + suffix for suffix in ("ar-control", "ar-panel", "mtp-panel", "mtp-control")]
    check([s["name"] for s in plan["work"]] == ["preflight-server"] + names
          and sorted(sealed["cases"]) == sorted(names), "quality order or task coverage")
    bench = read(evidence/bench_scope/"plan.json")

    def selection(step, label, arm):
        verify_step(step, label, arm, bench, automatic=automatic)

    result = tasks.replay_cases(remote, plan, sealed, window, bench, proof, source,
                                ("q2-ar", "q2-mtp"), native.ARMS, selection, native=True)
    for label, item in result["cases"].items():
        item["matched"] = all(set(item[k]) == set(tasks.TASKS) for k in ("identical_visible", "identical_counts"))
        item["qualified"] = (item["passes"] == [3, 3] and item["matched"]
                             and measured["cases"][label]["passed"])
    result["timing_plan"] = bench_plan
    result["qualified"] = all(item["qualified"] for item in result["cases"].values())
    return result


def table(data):
    for key, cell in data["cases"].items():
        mode = key.split("-")[1].upper()
        a, b = cell["passes"]
        visible, counts = (len(cell[k]) for k in ("identical_visible", "identical_counts"))
        yield (f"| Native HTTP {mode} | {a}/3 | {b}/3 | {visible}/3 | {counts}/3 | "
               + ("Pass" if cell["qualified"] else "Fail") + " |")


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
    check(data["qualified"], "unqualified native Q2 comparison")
