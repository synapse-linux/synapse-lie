#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Counterbalance the two native MTP timing orders and retain first uses."""
import argparse
import json
from pathlib import Path
from statistics import median

from c1_attention import MODEL, SWITCH, compare, release, report, table
from report import check, read, sha

REVERSE = "b8fa74d2a103700a95ab933c4d7697d7d3f510e55bbc39f08db9f5133df8e2f3"


def order(steps, model):
    return "".join("A" if "-control-" in item["name"] else "B"
                   for item in steps if item["name"].startswith(f"timing-{model}-"))


def contrast(earlier, later):
    """First two calls are in opposite order. Compare first vs second separately."""
    check(earlier["order"] + later["order"] in
          ("ABBAABBABAABBAAB", "BAABBAABABBAABBA"), "order unchanged")
    initial = []
    for group in (earlier, later):
        first, second = (("control", "candidate") if group["order"][0] == "A"
                         else ("candidate", "control"))
        initial.append(dict(first=first,
                            pp_extra_ms=2048e3*(1/group["pp"][first][0]-1/group["pp"][second][0]),
                            tg_extra_ms=128e3*(1/group["tg"][first][0]-1/group["tg"][second][0])))
    paired = {phase: earlier[phase]["paired_pct"] + later[phase]["paired_pct"]
              for phase in ("pp", "tg")}
    return dict(first_use=initial, pp_wins=sum(d > 0 for d in paired["pp"]),
                pp_median_pct=median(paired["pp"]), tg_median_pct=median(paired["tg"]),
                worst_tg_pct=min(paired["tg"]), passed_both=earlier["passed"] and later["passed"])


def reverse(root):
    first = root.with_name("g01-unified-c1-softmax-model2k-20261212-r1")
    prior = report(first)
    before = read(first / "plan.json")
    check(sha(first / "plan.json") == MODEL, "original plan")
    plan, review, record = release(root, REVERSE, prior["windows"]["model"])
    check(plan["reference_plan_sha256"] == MODEL, "missing comparison")
    for key in ("qualification", "archived_outputs", "model_assets", "tokens_sha256", "review_sha256",
                "isa_receipt_sha256", "kernel_diff_sha256", "build_source_manifest_sha256"):
        check(plan[key] == before[key], "changed " + key)
    for field in ("assets", "work"):
        normalized = json.loads(json.dumps(plan[field]).replace(root.name, first.name))
        if field == "work":
            check(sorted(normalized, key=lambda x: x["name"]) ==
                  sorted(before[field], key=lambda x: x["name"]), "commands changed")
        else:
            check(normalized == before[field], "assets changed")
    result = dict(source=prior["source"], binary=plan["assets"]["bench"]["sha256"],
                  original=prior["windows"]["model"], reverse=record, gate=plan["qualification"],
                  tokens_sha256=plan["tokens_sha256"], models={}, contrasts={})
    for model in ("q2", "q4"):
        anchor = next(step for step in before["work"] if step["name"] == f"timing-{model}-control-a")
        env = {k: v for k, v in anchor["env"].items() if k != SWITCH}
        now = compare(root, model, read(root / "remote/tokens.json"), plan, review["workloads"][model], env)
        now["order"] = order(plan["work"], model)
        old = prior["models"][model]
        old["order"] = order(before["work"], model)
        result["models"][model] = now
        result["contrasts"][model] = contrast(old, now)
    passed = all(cell["passed"] for cell in result["models"].values())
    check(passed == review["qualified"], "joint decision")
    result["passed"] = passed
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    data = reverse(args.scope.resolve())
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in table(data):
            check(lines.count(row) == 1, "stale or duplicate row " + row)
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
