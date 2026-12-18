#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the Q2 first-block expert width check on identical HTTP tasks."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median

import c1_chunk_experts as experts
import c1_task_replay as tasks
from c1_attention import release
from report import check, read, sha

PLAN = "240c71aeea943ceaaea6bde643000e72ab9afc0418b3f64541d9478dcbb16891"
RUN = "g01-q2-first-down-20261218-r1"
ORDER = {"ar": "abba", "mtp": "baab"}


def check_arm(lines, arm):
    check(arm in ("a", "b"), "unknown arm")
    marks = [line for line in lines if line.startswith("G01_FIRST_DOWN")]
    check(marks == [f"G01_FIRST_DOWN {int(arm == 'a')} 1"] * len(tasks.TASKS),
          "changed first down route")


def totals(records):
    """Report summed phase clocks only when all three requests completed."""
    durations = {"prefill_ms": [], "decode_ms": []}
    for task in tasks.TASKS:
        check(records[task]["status"] == 200, "incomplete task")
        m = records[task]["output"]["lie_timings"]
        check(m["valid"] and m["prefill_scope"] == "prepared_phase_elapsed"
              and m["scope"] == "synchronous_executor_calls", "changed clock")
        for key in durations:
            check(isfinite(m[key]) and m[key] > 0, "invalid duration")
            durations[key].append(m[key])
    return {key: sum(samples) for key, samples in durations.items()}


def report(evidence):
    root, parent = evidence / RUN, evidence / experts.RUN
    _, _, previous = release(parent, experts.PLAN)
    plan, review, record = release(root, PLAN, previous)
    remote = root / "remote"
    fixture = evidence / "g01-q2-ar-key-quality-20261217-r1" / "plan.json"
    check(sha(fixture) == plan["fixture_plan"], "changed fixture")
    base = read(fixture)
    proof, original = read(root / "proof.json"), read(parent / "proof.json")
    check(plan["parent_plan"] == experts.PLAN and plan["source"] == original["source"] == proof["source"]
          and sha(root / "proof.json") == plan["build_proof_sha256"]
          and proof["hip"] == original["hip"] and len(proof["hip"][1]) == 47
          and proof["sha256"]["native"] == original["sha256"]["server"]
          and proof["sha256"]["server"] == plan["assets"]["server"]["sha256"]
          and all(sha(root / f) == h for f, h in proof["observer"].items()), "changed build")
    check(sha(parent / "proof.json") == read(parent / "plan.json")["build_receipt_sha256"]
          and sha(root / "window.py") == plan["runner_sha256"], "changed parent or runner")
    for field in ("reference_inputs", "reference_tokens", "grader_sha256", "reference_quality_plan"):
        check(base[field] == plan[field], "changed " + field)
    check(sha(remote / "serve-staggered.py") == base["assets"]["driver"]["sha256"]
          and sha(remote / "review.stdout") == sha(root / "offline-review.json"), "changed inputs")
    order = [f"quality-q2-{mode}-{a}{i}" for mode, seq in ORDER.items() for i, a in enumerate(seq)]
    check([w["name"] for w in plan["work"]] == ["preflight-server", *order], "changed order")
    check(set(review["cases"]) == set(order), "missing scores")
    modes, passed = {}, 0
    for mode, seq in ORDER.items():
        answers, clocks = [], []
        for i, arm in enumerate(seq):
            key = f"quality-q2-{mode}-{arm}{i}"
            env = read(remote / (key+"-command.json"))["env"]
            expected = dict(PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib")
            if arm == "b":
                expected["G01_FIRST_DOWN_F32"] = "1"
            check(env == expected, "changed experiment selector")
            check_arm((remote / (key+".server.log")).read_text().splitlines(), arm)
            records = read(remote / (key+".result.json"))
            answers.append(tasks.answers(records, review["cases"][key], plan, mode))
            passed += sum(x["ok"] for x in answers[-1].values())
            clocks.append(totals(records))
        indices = ((0, 1), (3, 2)) if mode == "ar" else ((1, 0), (2, 3))
        pairs = [tasks.compare(answers[i], answers[j]) for i, j in indices]
        for pair in pairs:
            pair["f32"] = pair.pop("quad")
        stats = {arm: {k: median(row[k] for a, row in zip(seq, clocks) if a == arm)
                       for k in clocks[0]} for arm in "ab"}
        modes[mode] = dict(order=seq, trials=clocks, median=stats, pairs=pairs)
    check(review["all_tasks_passed"] == (passed == len(order)*len(tasks.TASKS)), "score mismatch")
    return dict(window=record, build=plan["source"], modes=modes, tokens=plan["reference_tokens"],
                passed=passed, tasks=len(order)*len(tasks.TASKS),
                server_sha256=proof["sha256"]["server"], all_tasks_passed=review["all_tasks_passed"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(report(parser.parse_args().evidence), indent=2, sort_keys=True, allow_nan=False))
