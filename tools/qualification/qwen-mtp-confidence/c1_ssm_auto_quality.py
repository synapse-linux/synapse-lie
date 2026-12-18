#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay automatic Q2 HTTP quality against each equivalent prior forced arm."""
import argparse
import json
from pathlib import Path

import c1_ssm_auto as timing
import c1_ssm_quality as reference
import c1_task_replay as tasks
from c1_attention import release
from c1_long_quad import SWITCH
from c1_ssm_frontier import SWITCH as PANEL
from report import check, read, sha

PLAN = "9d90705cc9cbe6ecc5c6c1388d68fbe575934cda3f003f67e0693b5b7f189caf"
SCOPE = "g01-unified-ssm-auto-quality-20261216-r1"
REFERENCE = "g01-unified-ssm-quality-20261213-r1"


def verify_automatic(step, bench, baseline, label, arm):
    """Reconstruct the opt-outs independently of the HTTP plan generator."""
    same, = [w for w in bench['work'] if w['name'] == f'timing-{label}-joint-a']
    prior, = [w for w in baseline['work'] if w['name'] == step['name']]
    env = same['env'].copy()
    check(env.pop('LIE_BENCH_FORCE_SNAPSHOT') == '1' and not {SWITCH, PANEL}.intersection(env),
          'forced benchmark')
    enabled = {'base': {}, 'control': {PANEL:'1'}, 'quad': {PANEL:'1', SWITCH:'1'}}[arm]
    check(prior['env'] == {**env, **enabled}, 'historical overrides')
    disabled = {key:'0' for key in (PANEL, SWITCH) if key not in enabled}
    check(step['env'] == {**env, **disabled}, 'automatic selector drift')


def matched_answers(before, after):
    """Count every HTTP answer once even though each arm participates in two comparisons."""
    comparisons = {}
    check(before["inputs"] == after["inputs"] and before["physical"] == after["physical"],
          "fixture changed")
    for mode in ("ar", "mtp"):
        label = "q2-" + mode
        for arm, suffix, group in (("base", "-joint", "control"), ("control", "", "control"),
                                   ("quad", "-joint", "candidate")):
            key = label + suffix
            previous = before["cases"][key][group]
            current = after["cases"][key][group]
            pair = tasks.compare(previous, current)
            comparisons[label + "-" + arm] = {k: pair[k] for k in (
                "passes", "identical_visible", "identical_counts", "regressions")}
    return comparisons


def report(evidence):
    root, previous = evidence/SCOPE, evidence/REFERENCE
    remote = root/"remote"
    measured, prior = timing.report(evidence), reference.report(evidence)
    plan, sealed, window = release(root, PLAN, measured["window"])
    check(measured["passed"] and prior["passed"] and not plan["rehearsal"] and plan["label"] == SCOPE
          and plan["parent_plan"] == plan["bench_plan"] == timing.PLAN
          and plan["reference_quality_plan"] == reference.PLAN, "comparison identity")
    old = read(previous/"plan.json")
    for k in ("model_assets", "fixture_plan", "reference_inputs", "reference_tokens",
              "review_sha256", "tokens_sha256", "grader_sha256", "cpu_limit_mc", "time_limit_s"):
        check(plan[k] == old[k], "quality protocol changed " + k)
    check(plan["assets"]["driver"]["sha256"] == old["assets"]["driver"]["sha256"] and
          sha(remote/"review.stdout") == sha(root/"offline-review.json") and
          sha(root/"window.py") == plan["runner_sha256"] and
          sha(Path(tasks.score.__file__)) == plan["grader_sha256"] and
          sha(evidence/timing.BUILD/"proof.json") == plan["build_proof_sha256"], "quality provenance")
    proof = measured["builds"]
    check(read(remote/"preflight-server.stdout") == proof["binaries"]["server"]["identity"]
          == plan["assets"]["server"]["identity"], "server build")
    check([s["name"] for s in plan["work"]] == [s["name"] for s in old["work"]]
          and len(sealed["cases"]) == 6, "quality order or task coverage")
    bench = read(evidence/timing.SCOPE/"plan.json")
    result = tasks.replay(remote, plan, sealed, window, bench, proof, timing.SOURCE,
                          baseline=old, automatic_check=verify_automatic)
    paired = matched_answers(prior, result)
    result.update(previous_window=prior["window"], previous_build=prior["build"],
                  timing_plan=timing.PLAN, previous_binary=prior["binary"], comparisons=paired)
    result["matched"] = all(len(c[k]) == len(tasks.TASKS) for c in paired.values()
                            for k in ("identical_visible", "identical_counts"))
    return result


def table(data):
    for key, cell in data["comparisons"].items():
        _, mode, arm = key.split("-")
        a, b = cell["passes"]
        visible, counts = (len(cell[k]) for k in ("identical_visible", "identical_counts"))
        yield (f"| Q2 HTTP {mode.upper()} | {arm} | {a}/3 | {b}/3 | {visible}/3 | {counts}/3 | "
               + (", ".join(cell["regressions"]) or "none") + " |")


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
