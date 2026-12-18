#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the eight-user Q2 MTP attention comparison and price its decode calls."""
import argparse
from collections import Counter
import json
from pathlib import Path

import c8_sparse_attention as ar
from c1_attention import release
from c8_pairs import COUNTS
from c8_serial_compare import intervals, service, state_delta, trial, typed_sections
from c8_serial_result import rows
from report import check, read, sha

PLAN = "e37fcd0b8b8ac98db255c8dc65b00f5f9c7174bf39790e23361fe1f1ba287919"
RUN = "g01-q2-c8-sparse-mtp-20261218-r1"
A, B = "mtp", "mtpsparse"
ABBA, BAAB = (A, B, B, A), (B, A, A, B)
ORDER = ABBA + BAAB


def controls(plan, base, original):
    check(plan["source"] == ar.BUILD and not plan["rehearsal"]
          and plan["source_plan"] == ar.REVERSE_PLAN and len(plan["work"]) == 12,
          "unexpected source or scope")
    for field in ("tokens_sha256", "expected", "model_assets", "storage", "boot_id"):
        check(base[field] == original[field] == plan[field], "changed "+field)
    for binary in ("probe", "bench"):
        check(plan["assets"][binary]["sha256"] == original["assets"][binary]["sha256"],
              "AR and MTP executables differ")
    for i, arm in enumerate((A, B)+ORDER):
        ref = base["work"][4 if i < 2 else 9]
        name = f"q2-{arm}-0-probe" if i < 2 else f"q2-{arm}-{i-1}-bench"
        env = dict(ref["env"])
        check(ar.FLAG not in env and "--mtp" in ref["argv"]
              and env["LIE_QWEN_MTP_DS4_DEPTH"] == "2", "wrong MTP reference")
        if arm == B:
            env[ar.FLAG] = "1"
        argv = [arg.replace(ar.history.RUN, RUN).replace(ref["name"], name) for arg in ref["argv"]]
        check(plan["work"][i+2] == dict(ref, argv=argv, env=env, name=name), "different workload")


def probes(remote, review, previous, baseline):
    layouts, evidence = {}, {}
    for arm in (A, B):
        trace = review["probes"][arm]
        lines = (remote/f"q2-{arm}-0-probe.stderr").read_text().splitlines()
        marks = ar.validate_marks(lines, arm == B)
        layouts[arm] = typed_sections(lines, 135)
        grants = intervals(lines)
        check(trace["gaps"] == [1]*7 and trace["widths"] == previous["widths"]
              and len(trace["widths"]) == 99 and trace["frontiers"] == previous["frontiers"],
              "different schedule or MTP state")
        evidence[arm] = dict(grouped=marks, intervals=grants,
                             calls_by_width=dict(sorted(Counter(trace["widths"]).items())))
    check(layouts[A] == layouts[B], "different MTP sections")
    # Compare identical inputs across modes, accounting for the predictor-only state.
    ref = typed_sections((baseline/"q2-ar-0-probe.stderr").read_text().splitlines(), 128)
    shared = [state_delta(x, y) for x, y in zip(ref, layouts[A], strict=True)]
    frontiers = read(baseline/"review.stdout")["probes"]["ar"]["frontiers"]
    check(shared == [127]*8 and len(frontiers) == 8 and
          all(x["logits"] == y["logits"] for x, y in zip(frontiers, previous["frontiers"], strict=True)),
          "target frontiers differ")
    return dict(observed=evidence, equal_mtp_sections=sum(map(len, layouts[A])),
                common_ar_sections=sum(shared), equal_logits=8)


def compare_service(samples, control):
    """Same inputs and selector, separate AR windows. No randomized mode claim."""
    check(tuple(s["arm"] for s in samples) == ORDER and len(control) == len(samples),
          "unbalanced service comparison")
    costs = {}
    for arm in (A, B):
        group = [s for s in samples if s["arm"] == arm]
        other = [t for s, t in zip(samples, control, strict=True) if s["arm"] == arm]
        check(all(s["executor_calls"] == 99 and s["service_ns"] == s["ns"]["decode"]
                  and (s["accepted"], s["drafted"]) == (330, 686) for s in group),
              "different decode work")
        cost = service(arm, group)
        target = sum(t["decode"] for t in other)
        check(all(t["decode"] > 0 for t in other), "invalid AR service")
        cost.update(ar_service_ns=target, ar_calls=135*len(group),
                    ar_ms_per_call=target/1e6/(135*len(group)),
                    break_even_ms=target/1e6/cost["calls"],
                    tg_vs_ar_pct=100*(target/cost["service_ns"]-1))
        costs[arm] = cost
    return costs


def report(evidence):
    control = ar.both(evidence)
    root = evidence/RUN
    remote = root/"remote"
    baseline, past = (evidence/run/"remote" for run in (ar.RUN, ar.history.RUN))
    plan, review, record = release(root, PLAN, control["reverse"]["window"])
    check(sha(past/"plan.json") == ar.history.PLAN and
          all(review[k] for k in ("same_state", "exact", "dispatch")), "failed independent gate")
    controls(plan, read(past/"plan.json"), read(baseline/"plan.json"))
    state = probes(remote, review, read(past/"review.stdout")["probes"][A], baseline)
    reference = rows(past, "q2-mtp-1-bench")
    samples = [trial(remote, reference, review["trials"][step["name"]], review["probes"][arm])
               for arm, step in zip(ORDER, plan["work"][4:], strict=True)]
    costs = compare_service(samples, control["times_ns"]+control["reverse"]["times_ns"])
    rates = {label: {phase: ar.rates(group, phase, order, arms=ABBA) for phase in COUNTS}
             for label, group, order in (("first", samples[:4], ABBA), ("reverse", samples[4:], BAAB),
                                         ("both", samples, ORDER))}
    return dict(window=record, build=ar.BUILD, tokens_sha256=plan["tokens_sha256"], probes=state,
                case="Q2 depth-two MTP C8, 8192 each, PP2048, TG128, 16K capacity, cold-exclusive, cache off",
                selector=ar.FLAG, schedule=list(ORDER), times_ns=[s["ns"] for s in samples],
                exact_streams=sum(t["exact_rows"] for t in review["trials"].values()),
                rates=rates, peak_cpu_mc=max(s["peak_cpu_mc"] for s in samples),
                ar_plans=[ar.PLAN, ar.REVERSE_PLAN], service=costs)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(report(parser.parse_args().evidence), indent=2, sort_keys=True))
