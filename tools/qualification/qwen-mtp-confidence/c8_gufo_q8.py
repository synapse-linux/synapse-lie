#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the Q8 projection check and the independent original Q2 MTP comparison."""
import argparse
from collections import Counter
import json
from math import isfinite
from pathlib import Path
import runpy
from statistics import median

import c8_sparse_attention as sparse
import c8_sparse_mtp as prompt
import c8_sparse_tasks as tasks
from c1_attention import release
from c8_pairs import COUNTS
from c8_serial_compare import intervals, service, trial, typed_sections
from c8_serial_result import rows
from report import check, read, sha

BUILD = "bb571b6f7e71808eb79bd81746ab0c1b6abd06f9"
DEVICE = "g01-c8-gufo-q8-device-20261218-r1"
SYNTHETIC = "9c4ba345653ceede547b5bd0e0fc1711ffa67b0f8494e69ea713eb39961ae5ae"
RUN = "g01-q2-c8-gufo-mtp-20261218-r1"
PLAN = "ae23dedb41a8d36b799b59f5a231d2cd5be1e17d7a0abae73beaacbe13d685a7"
A, B = "mtpbase", "mtpgufo"
FLAG = "LIE_DIAG_QWEN_BATCH_Q8_OUTPUT"
ABBA, BAAB = (A, B, B, A), (B, A, A, B)
ORDER = ABBA + BAAB


def device_samples(records):
    """Four numerical patterns then six permutations. Time per projection, never TG."""
    reference = [dict(pattern=p, width=n, matched=n*2560)
                 for p in (1, 2, 3, 0) for n in range(9, 17)]
    check(len(records) == 50 and records[:32] == reference, "device parity inventory")
    orders = ((0, 1, 2), (2, 1, 0), (1, 2, 0), (0, 2, 1), (2, 0, 1), (1, 0, 2))
    timings = [[], [], []]
    for i, order in enumerate(orders):
        for j, arm in enumerate(order):
            row = records[32+3*i+j]
            t = row["ms"]
            check(row == dict(order=i, arm=arm, calls=32, ms=t) and isfinite(t) and t > 0,
                  "time or order changed")
            timings[arm].append(t*1000/32)
    return dict(matched=sum(r["matched"] for r in reference),
                medians_us=[median(s) for s in timings], samples_us=timings,
                gains=[[100*(1-y/x) for x, y in zip(group, timings[2], strict=True)]
                       for group in timings[:2]])


def device(evidence):
    parent = tasks.report(evidence)["window"]
    root = evidence/DEVICE
    plan, review, record = release(root, SYNTHETIC, parent)
    remote = root/"remote"
    check(plan["source"] == BUILD and plan["source_plan"] == tasks.PLAN
          and plan["qualification"]["shape"] == [6144, 2560]
          and plan["qualification"]["widths"] == [9, 16], "wrong fixture")
    data = device_samples([json.loads(r) for r in (remote/"q8-device.stdout").read_text().splitlines()])
    check(review == dict(data, plan_sha256=SYNTHETIC), "device reviewer disagreement")
    return dict(window=record, plan_sha256=SYNTHETIC, **data)


def marks(lines, widths, enabled):
    """Count successful host submissions by real verification width, separate from GPU timing."""
    eligible = [w for w in widths if 9 <= w <= 16]
    check(len(eligible) == 86 and eligible.count(16) == 76, "target width population")
    actual = [line for line in lines if line.startswith("G01_Q8 ")]
    expected = [f"G01_Q8 8 6144 2560 {n} 0 0" for n in eligible for _ in range(48)] if enabled else []
    check(actual == expected, "wrong target route, order or return code")
    return len(actual)


def controls(plan, original):
    check(plan["source"] == BUILD and not plan["rehearsal"] and plan["source_plan"] == SYNTHETIC
          and plan["reference_plan_sha256"] == prompt.PLAN and len(plan["work"]) == 12,
          "unexpected source or plan")
    for field in ("tokens_sha256", "expected", "model_assets", "storage", "boot_id", "cpu_limit_mc"):
        check(plan[field] == original[field], "unexpected "+field)
    for i, arm in enumerate((A, B)+ORDER):
        ref = original["work"][i+2]
        name = ref["name"].replace("mtpsparse" if arm == B else "mtp", arm)
        env = dict(ref["env"])
        check("--mtp" in ref["argv"] and env["LIE_QWEN_MTP_DS4_DEPTH"] == "2"
              and FLAG not in env and env["LIE_DIAG_QWEN_BATCH_WITNESS"] == str(int(i < 2)),
              "invalid MTP control")
        env[sparse.FLAG] = "1"
        if arm == B:
            env[FLAG] = "gufo"
        argv = [arg.replace(prompt.RUN, RUN).replace(ref["name"], name) for arg in ref["argv"]]
        check(plan["work"][i+2] == dict(ref, argv=argv, env=env, name=name), "workload mismatch")


def probes(remote, review, original):
    old = read(original/"review.stdout")["probes"][prompt.B]
    lines = (original/"q2-mtpsparse-0-probe.stderr").read_text().splitlines()
    sections = typed_sections(lines, 135)
    widths = [int(l.split("target_rows=")[1]) for l in lines if l.startswith("LIE_QWEN_MTP_BATCH_WITNESS ")]
    result = {}
    for arm in (A, B):
        trace = review["probes"][arm]
        lines = (remote/f"q2-{arm}-0-probe.stderr").read_text().splitlines()
        count = marks(lines, widths, arm == B)
        check(trace["target_widths"] == widths and trace["biased_output_count"] == count,
              "verification population differs")
        check(trace["widths"] == old["widths"] and len(trace["widths"]) == 99
              and trace["frontiers"] == old["frontiers"] and trace["gaps"] == [1]*7
              and typed_sections(lines, 135) == sections, "changed state, logits or schedule")
        result[arm] = dict(grouped=sparse.validate_marks(lines, True), intervals=intervals(lines),
                           submissions=count, verified_by_width=dict(sorted(Counter(widths).items())))
    return result


def compare(samples):
    clocks, costs = {}, {}
    for arm in (A, B):
        cohort = [s for s in samples if s["arm"] == arm]
        check(all((s["accepted"], s["drafted"], s["executor_calls"]) == (330, 686, 99)
                  and s["service_ns"] == s["ns"]["decode"] for s in cohort),
              "different decode work")
        costs[arm] = service(arm, cohort, speculative=True)
    for label, group, order in (("first", samples[:4], ABBA), ("reverse", samples[4:], BAAB),
                                ("both", samples, ORDER)):
        clocks[label] = {key: sparse.rates(group, key, order, arms=ABBA) for key in COUNTS}
    gain = all(c["decode"]["pooled_pct"] > 0 for c in clocks.values())
    losses = [f"{label}/{key}" for label, phases in clocks.items()
              for key, result in phases.items() if result["loss"]]
    return dict(rates=clocks, service=costs, losses=losses, both_orders_improved=gain)


def report(evidence):
    fixture = device(evidence)
    root = evidence/RUN
    remote, original = root/"remote", evidence/prompt.RUN/"remote"
    plan, review, record = release(root, PLAN, fixture["window"])
    check(sha(original/"plan.json") == prompt.PLAN, "wrong reference")
    controls(plan, read(original/"plan.json"))
    check(all(review[k] for k in ("same_state", "exact", "dispatch")) and
          review == runpy.run_path(str(remote/"review.py"))["review_modes"](remote, PLAN),
          "review disagreement")
    state = probes(remote, review, original)
    reference = rows(original, "q2-mtpsparse-2-bench")
    samples = [trial(remote, reference, review["trials"][step["name"]], review["probes"][arm])
               for step, arm in zip(plan["work"][4:], ORDER, strict=True)]
    return dict(window=record, build=BUILD, device=fixture, probes=state, schedule=ORDER,
                selector=FLAG+"=gufo", tokens_sha256=plan["tokens_sha256"],
                exact_streams=sum(t["exact_rows"] for t in review["trials"].values()),
                times_ns=[s["ns"] for s in samples], peak_cpu_mc=max(s["peak_cpu_mc"] for s in samples),
                **compare(samples))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--device-only", action="store_true")
    args = parser.parse_args()
    print(json.dumps((device if args.device_only else report)(args.evidence), sort_keys=True, indent=2))
