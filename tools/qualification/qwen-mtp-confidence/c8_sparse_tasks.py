#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare original-weight Q2 task answers using the archived independent oracle."""
import argparse
import json
from pathlib import Path
import runpy

import c8_sparse_attention as ar
import c8_sparse_mtp as mtp
import c8_serial_task_result as tasks
from c1_attention import release
from c8_serial_compare import state_delta
from report import check, read, sha

PLAN = "08dc0ccac9593ba9097a33fb936968bd9d6c3f07b0e1507a642e7ca4303e7453"
RUN = "g01-q2-c8-sparse-tasks-20261218-r1"
ARMS = ar.ARMS[:2]+mtp.ABBA[:2]


def compare(remote, review, tasks_by_group, vocab, prior):
    groups = {}
    for group in tasks.GROUPS:
        results = groups[group] = {}
        layouts, answers, logits = {}, {}, {}
        cases = tasks_by_group[group]["cases"]
        for arm in ARMS:
            mode = "ar" if arm.startswith("ar") else "mtp"
            key = f"q2-{arm}-{group}-probe"
            trial = review["trials"][key]
            state, outputs, row = tasks.observe(remote, trial, key, mode, cases, vocab)
            layouts[arm], answers[arm] = state, outputs
            logits[arm] = [f["logits"] for f in trial["events"]["frontiers"]]
            lines = (remote/(key+".stderr")).read_text().splitlines()
            row["grouped"] = ar.validate_marks(lines, arm.endswith("sparse"))
            row["changed_from_control"] = [c for c, a, b in zip(cases, answers[mode], outputs, strict=True)
                                           if a != b]
            archived = prior[group][mode]
            row["changed_from_archive"] = [c for c, a, b in
                                            zip(cases, archived["output_hashes"], row["output_hashes"],
                                                strict=True) if a != b]
            row["changed_grade"] = [c for c in cases if row["grades"][c] != archived["grades"][c]]
            results[arm] = row
            check(logits[arm] == logits["ar"] and len(logits[arm]) == 8, "changed prompt logits")
            check(layouts[mode] == state, "changed prompt state")
        for arm, row in results.items():
            check(not any(row[k] for k in ("changed_grade", "changed_from_archive", "changed_from_control")),
                  f"task drift in {group}/{arm}")
            check(answers[arm] == answers["ar"], f"AR/MTP answers differ in {group}/{arm}")
        check([state_delta(x, y) for x, y in zip(layouts["ar"], layouts["mtp"], strict=True)] == [127]*8,
              "AR/MTP target states differ")
    return groups


def report(evidence):
    source = mtp.report(evidence)
    archived = tasks.report(evidence)
    root = evidence/RUN
    remote = root/"remote"
    plan, review, record = release(root, PLAN, source["window"])
    ref = read(evidence/mtp.RUN/"remote/plan.json")
    check(plan["source"] == ar.BUILD and plan["source_plan"] == mtp.PLAN
          and plan["assets"]["probe"]["sha256"] == ref["assets"]["probe"]["sha256"]
          and plan["qualification"]["fixture"] == tasks.PLAN, "wrong task selection")
    for field in ("model_assets", "boot_id", "cpu_limit_mc", "storage"):
        check(plan[field] == ref[field], "wrong "+field)
    pairs = plan["work"][1:]
    check([x["name"] for x in pairs] == [f"q2-{arm}-{group}-probe"
                                         for group in tasks.GROUPS for arm in ARMS], "unexpected order")
    for control, candidate in zip(pairs[::2], pairs[1::2], strict=True):
        check(ar.FLAG not in control["env"] and candidate["env"] == control["env"] | {ar.FLAG: "1"}
              and candidate["argv"] == [s.replace(control["name"], candidate["name"])
                                        for s in control["argv"]], "another option changed")
    check(review == runpy.run_path(str(remote/"review.py"))["review_tasks"](remote, PLAN),
          "task reviewer disagreement")
    _, material, vocab = tasks.inputs(evidence, plan, remote)
    groups = compare(remote, review, material, vocab, archived["trials"])
    return dict(window=record, build=plan["source"], fixture=tasks.PLAN,
                groups=groups, inputs=material, selector=ar.FLAG)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(report(parser.parse_args().evidence), sort_keys=True, indent=2))
