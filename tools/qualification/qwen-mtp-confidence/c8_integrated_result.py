#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile automatic and explicit routes with the same executable and cold C8 prompts."""
import argparse
from collections import Counter
from itertools import permutations
import json
from pathlib import Path

from c1_attention import release
from c8_integrated import commands, reviewer, KEYS, ORDERS
from c8_integrated_images import audit
import c8_serial_compare as control
import c8_serial_decode_result as previous
import c8_serial_result as first
from report import check, read, sha

PLAN = "3d3500d76077efd8b5a7a3d9ce101c52d226801d4dda8a31ff2297204ae61825"
RUN = "g01-q2-c8-integrated-20261217-r1"
BUILD = "e689239b56a31c5f43b6f5bf61a9a59102edc1eb"
LABELS = {"arexplicit": "AR explicit", "ar": "AR automatic",
          "mtpexplicit": "MTP explicit", "mtp": "MTP automatic"}


def order(orders):
    check(len(orders) == 4 and all(sorted(row) == sorted(KEYS) for row in orders)
          and all(set(col) == set(KEYS) for col in zip(*orders))
          and Counter(pair for row in orders for pair in zip(row, row[1:]))
          == Counter(permutations(KEYS, 2)), "unbalanced orders")
    return [f"q2-{KEYS[key]}-{i}-bench" for i, row in enumerate(orders, 1) for key in row]


def summary(trials):
    check([s["name"] for s in trials] == order(ORDERS), "missing or misordered run")
    groups, costs, effects = {}, {}, {}
    for arm in LABELS:
        cohort = [s for s in trials if s["arm"] == arm]
        groups[arm] = control.clocks(cohort, 4)
        cost = costs[arm] = control.service(arm, cohort, speculative=arm.startswith("mtp"))
        cost["calls_per_cohort"] = cost["calls"]/4
    for mode in ("ar", "mtp"):
        delta = effects[mode] = control.compare(groups[mode+"explicit"], groups[mode])
        for key, threshold in previous.LIMITS.items():
            phase = delta[key]
            phase.update(wins=sum(x > 0 for x in phase["paired_pct"]),
                         loss=phase["pooled_pct"] < -threshold)
    target = costs["ar"]["service_ns"]
    return dict(phases=groups, service=costs, effects=effects,
                automatic_mtp_vs_ar=control.compare(groups["ar"], groups["mtp"]),
                mtp_break_even_ms=target/1e6/costs["mtp"]["calls"],
                spread_limits_pct=previous.LIMITS)


def probes(remote, prior, review):
    layouts, details = {}, {}
    for arm in LABELS:
        name = f"q2-{arm}-0-probe"
        log = remote/(name+".stderr")
        lines = log.read_text().splitlines()
        trace = review["probes"][arm]
        old = "ar" if arm.startswith("ar") else "both"
        sections = 128 if old == "ar" else 135
        layouts[arm] = control.typed_sections(lines, sections)
        ref = prior/f"q2-{old}-0-probe.stderr"
        check(layouts[arm] == control.typed_sections(ref.read_text().splitlines(), sections),
              "changed typed state since matched verifier comparison")
        check(trace["owners"] == 8 and trace["gaps"] == [1]*7 and max(trace["widths"]) == 8
              and trace["routes"] == [[36, 0, 46, 46]]*32, "changed prompt or decode geometry")
        details[arm] = dict(events=trace["records"], owners=trace["owners"], gap_calls=trace["gaps"],
                            intervals=control.intervals(lines), host_per_chunk=trace["routes"][0],
                            widths=dict(Counter(trace["widths"])), gdn_pairs=review["pairs"][arm],
                            frontiers=trace["frontiers"], trace_sha256=sha(log))
    shared = [control.state_delta(a, m) for a, m in zip(layouts["ar"], layouts["mtp"], strict=True)]
    check(shared == [127]*8, "common state differs")
    return dict(arms=details, shared_sections=shared)


def report(evidence):
    scope = evidence/RUN
    remote = scope/"remote"
    origin = evidence/first.RUN
    ref = evidence/previous.RUN
    prior = previous.report(evidence)
    plan, review, record = release(scope, PLAN, prior["window"])
    base = read(ref/"plan.json")
    check(plan["source_plan"] == previous.PLAN == sha(ref/"plan.json")
          and plan["reference_plan_sha256"] == first.PLAN == sha(origin/"plan.json"),
          "unsealed control")
    for field in ("model_assets", "tokens_sha256", "boot_id", "cpu_limit_mc", "storage", "expected"):
        check(plan[field] == base[field], "wrong "+field)
    check(plan["orders"] == list(ORDERS) and plan["work"] == commands(base, plan["assets"])
          and plan["qualification"]["arms"] == KEYS and not plan["rehearsal"]
          and read(remote/"storage.json")["method"] == "CCOB", "incorrect workload")
    pins = audit(origin, scope, plan)
    check(pins["build"] == BUILD and pins["images"] == 47, "wrong application or image count")
    source = reviewer((ref/"remote/review.py").read_text())
    check(source == (remote/"review.py").read_text(), "altered reviewer")
    namespace = {"__name__": "local_replay"}
    exec(compile(source, "verified-review.py", "exec"), namespace)
    check(review == namespace["review_modes"](remote, PLAN) and review["same_logits"]
          and review["same_state"], "review mismatch")
    references = {k: first.rows(ref/"remote", f"q2-{k}-1-bench") for k in ("ar", "both")}
    samples = []
    for step in plan["work"][6:]:
        name = step["name"]
        arm = name.split("-")[1]
        baseline = references["ar" if arm.startswith("ar") else "both"]
        samples.append(control.trial(remote, baseline, review["trials"][name], review["probes"][arm]))
    return dict(window=record, orders=list(ORDERS), inputs_sha256=plan["tokens_sha256"],
                policy="cold-exclusive", probes=probes(remote, ref/"remote", review),
                outputs=plan["expected"]["q2-ar"]["outputs"], trials=samples,
                **pins, **summary(samples))


def table(data):
    lines = ["| Rebuilt Q2 C8 | Pooled PP | PP range | Pooled TG | TG range | Calls per cohort | Mean ms per call |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm, label in LABELS.items():
        row = [label]
        for phase in ("prefill", "decode"):
            v = data["phases"][arm][phase]
            row.extend([f"{v['pooled']:.2f}", f"{min(v['rates']):.2f}–{max(v['rates']):.2f}"])
        cost = data["service"][arm]
        row += [f"{cost['calls_per_cohort']:g}", f"{cost['ms_per_call']:.2f}"]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    result = report(args.evidence)
    if args.check_table:
        check(table(result) in args.check_table.read_text(), "Q2 integrated table drift")
    print(table(result) if args.table else json.dumps(result, indent=2, sort_keys=True))
