#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Fixed prompt kernels, four decoder treatments, independent AR brackets."""
import argparse
from collections import Counter
from itertools import permutations
import json
from pathlib import Path

from c1_attention import release
import c8_ram_result as ram
import c8_serial_compare as control
from c8_serial_decode import ARMS, ORDERS, commands, reviewer
from report import check, read, sha

PLAN = "b48ddeb47bcc539a68d3cc1ab3ede54f7df42f5ddb1a2f997c7b815861a1f3ca"
RUN = "g01-q2-c8-decode-serial-20261217-r1"
LIMITS = {"prefill": 1.361, "decode": 2.160}
LABELS = {"ar": "AR", "base": "MTP", "gdn": "MTP + GDN", "hc": "MTP + HC", "both": "MTP + GDN and HC"}


def expected_order(orders):
    check(len(orders) == 4 and all(sorted(row) == sorted(ARMS) for row in orders)
          and all(set(col) == set(ARMS) for col in zip(*orders))
          and Counter(pair for row in orders for pair in zip(row, row[1:]))
          == Counter(permutations(ARMS, 2)), "unbalanced orders")
    return (["q2-ar-1-bench"] +
            [f"q2-{ARMS[key]}-{i}-bench" for i, row in enumerate(orders, 1) for key in row] +
            ["q2-ar-2-bench"])


def summary(trials):
    check([s["name"] for s in trials] == expected_order(ORDERS), "missing or misordered run")
    groups, costs, effects = {}, {}, {}
    for arm in LABELS:
        cohort = [s for s in trials if s["arm"] == arm]
        repetitions = 2 if arm == "ar" else 4
        groups[arm] = control.clocks(cohort, repetitions)
        cost = costs[arm] = control.service(arm, cohort)
        cost["calls_per_cohort"] = cost["calls"]/repetitions
        if arm == "ar":
            continue
        # The two AR brackets are controls, never fabricated pairs.
        target = costs["ar"]["service_ns"]*repetitions/2
        cost.update(break_even_ms=target/1e6/cost["calls"],
                    required_cost_cut_pct=100*(1-target/cost["service_ns"]))
        cost["vs_ar_pct"] = {p: 100*(value["pooled"]/groups["ar"][p]["pooled"]-1)
                             for p, value in groups[arm].items()}
        if arm == "base":
            continue
        delta = effects[arm] = control.compare(groups["base"], groups[arm])
        for key, threshold in LIMITS.items():
            phase = delta[key]
            phase.update(wins=sum(x > 0 for x in phase["paired_pct"]),
                         loss=phase["pooled_pct"] < -threshold)
        tg = delta["decode"]
        tg["lead"] = tg["wins"] == 4 and tg["pooled_pct"] > LIMITS["decode"]
    return dict(phases=groups, service=costs, effects=effects, spread_limits_pct=LIMITS)


def probes(remote, previous, review):
    layouts, details = {}, {}
    for arm in LABELS:
        name = f"q2-{arm}-0-probe"
        log = remote/(name+".stderr")
        lines = log.read_text().splitlines()
        trace = review["probes"][arm]
        old = "ar" if arm == "ar" else "both"
        sections = 128 if arm == "ar" else 135
        layouts[arm] = control.typed_sections(lines, sections)
        ref = previous/f"q2-{old}-0-probe.stderr"
        check(layouts[arm] == control.typed_sections(ref.read_text().splitlines(), sections),
              "changed typed state since prompt comparison")
        check(trace["owners"] == 8 and trace["gaps"] == [1]*7 and max(trace["widths"]) == 8
              and trace["routes"] == [[36, 0, 46, 46]]*32, "changed prompt or decode geometry")
        details[arm] = dict(events=trace["records"], owners=trace["owners"], gap_calls=trace["gaps"],
                            intervals=control.intervals(lines), host_per_chunk=trace["routes"][0],
                            widths=dict(Counter(trace["widths"])), gdn_pairs=review["pairs"][arm],
                            frontiers=trace["frontiers"], trace_sha256=sha(log))
    shared = [control.state_delta(a, m) for a, m in zip(layouts["ar"], layouts["base"], strict=True)]
    return dict(arms=details, shared_sections=shared)


def report(evidence):
    scope = evidence/RUN
    remote = scope/"remote"
    previous = evidence/control.RUN
    prior = ram.report(evidence)
    plan, review, record = release(scope, PLAN, prior["window"])
    base = read(previous/"plan.json")
    check(plan["source_plan"] == control.PLAN == sha(previous/"plan.json"), "unsealed comparator")
    for field in ("model_assets", "tokens_sha256", "boot_id", "cpu_limit_mc", "storage",
                  "retained_assets", "expected"):
        check(plan[field] == base[field], "wrong "+field)
    check(plan["orders"] == list(ORDERS) and plan["work"] == commands(base, RUN)
          and not plan["assets"] and plan["qualification"]["arms"] == ARMS
          and read(remote/"storage.json")["method"] == "retained-CCOB", "incorrect workload")
    # The retained executables have a common native link and observer source.
    # Carry all four identities through, as in the earlier serial report.
    origin = evidence/control.control.RUN
    check(sha(origin/"plan.json") == control.control.PLAN and
          sha(origin/"proof.json") == read(origin/"plan.json")["build_receipt_sha256"],
          "changed link proof")
    binaries = read(origin/"proof.json")["sha256"]
    for key in ("bench", "probe"):
        check(binaries[key] == plan["retained_assets"][key]["sha256"] == sha(origin/"remote"/key),
              "wrong binary")
    source = reviewer((previous/"remote/review.py").read_text())
    check(source == (remote/"review.py").read_text(), "altered reviewer")
    namespace = {"__name__": "local_replay"}
    exec(compile(source, "verified-review.py", "exec"), namespace)
    check(review == namespace["review_modes"](remote, PLAN), "review drift")
    check(all(review[k] for k in ("same_logits", "same_mtp_state", "same_outputs", "same_counts")),
          "frontier or output mismatch")
    references = {k: control.control.rows(previous/"remote", f"q2-{k}-1-bench") for k in ("ar", "both")}
    samples = []
    for step in plan["work"][7:]:
        name = step["name"]
        arm = name.split("-")[1]
        ref = references["ar" if arm == "ar" else "both"]
        samples.append(control.trial(remote, ref, review["trials"][name], review["probes"][arm]))
    return dict(window=record, build=control.control.BUILD, binaries=binaries, orders=list(ORDERS),
                inputs_sha256=plan["tokens_sha256"], policy="cold-exclusive",
                probes=probes(remote, previous/"remote", review), outputs=plan["expected"]["q2-ar"]["outputs"],
                trials=samples, **summary(samples))


def table(data):
    lines = ["| Fixed Q2 prefill | Pooled PP | Median PP | Pooled TG | Median TG | Calls per cohort | Mean ms per call |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for arm, label in LABELS.items():
        row = [label]
        for phase in ("prefill", "decode"):
            v = data["phases"][arm][phase]
            row.extend([f"{v['pooled']:.2f}", f"{v['median']:.2f}"])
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
        check(table(result) in args.check_table.read_text(), "Q2 decode table drift")
    print(table(result) if args.table else json.dumps(result, indent=2, sort_keys=True))
