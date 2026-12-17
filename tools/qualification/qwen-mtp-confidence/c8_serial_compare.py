#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile prompt states and decoder service for the three Q2 C8 modes."""
import argparse
from collections import Counter
import hashlib
from itertools import permutations
import json
from pathlib import Path
from statistics import median
import struct

from c1_attention import release
import c8_modes as historical
import c8_pairs as pairs
from c8_serial_modes import ARMS, ORDERS, commands, reviewer
import c8_serial_result as control
from report import check, read, sha

PLAN = "a6de01d1a63fc71f25b615809a7eb60809960d25382d008003e86f896ac5262b"
RUN = "g01-q2-c8-mode-serial-20261217-r1"


def typed_sections(lines, count):
    """Key by role and layer. Predictor entries shift later section numbers."""
    users, parts = [], {}
    for line in lines:
        if line.startswith("G01_PART "):
            _, index, role, layer, *shape, digest = line.split()
            key = int(role), int(layer)
            check(key not in parts and int(index) == len(parts), "duplicate or shifted component")
            parts[key] = (tuple(map(int, shape)), digest)
        if line.startswith("G01_HC "):
            check(len(parts) == count, "short state")
            users.append(parts)
            parts = {}
    check(not parts and len(users) == 8, "wrong state population")
    return users


def state_delta(ar, mtp, *, prompt_tokens=8192):
    """Account for the predictor cursor explicitly. It is not a target tensor."""
    cursor = (12, 0)  # LIE_STATE_SCALAR, mtp_count_offset in kvc_qwen_state.c
    ancillary = {(13, 0), (65538, 0), (65539, 0)}
    check(prompt_tokens in (2048, 8192), "unsupported prompt length")
    rows = prompt_tokens - 1
    # kvc_qwen.c stores one block key per four complete predictor rows.
    predictor = {(3, 48): rows*1024, (4, 48): rows*1024,
                 (9, 48): rows*512, (10, 48): (rows//4)*256}
    check(ar.keys() <= mtp.keys() and mtp.keys()-ar.keys() == ancillary | predictor.keys(),
          "unmapped predictor component")
    for parts, position in ((ar, 0), (mtp, rows)):
        expected = hashlib.sha256(struct.pack("<I", position)).hexdigest()
        check(parts[cursor] == ((1, 1, 4, 4), expected), "wrong predictor cursor")
    for key, size in predictor.items():
        descriptor, digest = mtp[key]
        check(descriptor[-1] == size and digest == hashlib.sha256(bytes(size)).hexdigest(),
              "unexpected predictor history")
    common = ar.keys()-{cursor}
    check(all(ar[key] == mtp[key] for key in common), "shared prompt state changed")
    return len(common)


def intervals(lines, *, prompt_tokens=8192):
    """Audit the fixed C8 cohort from cold grant through the next decode."""
    check(prompt_tokens in (2048, 8192), "unsupported prompt length")
    grants = []
    active = pending = None
    admitted = []
    serial = 0
    for line in lines:
        if not line.startswith("G01_HTTP trace "):
            continue
        seq, kind, status, width, *fields = map(int, line.split()[2:])
        check(seq == serial + 1 and status == 0 and 1 <= width <= 8
              and len(fields) == 4*width, "lost or invalid trace event")
        serial = seq
        jobs = fields[::4]
        if kind == 0:
            check(width == 1 and jobs[0] not in admitted, "duplicate admission")
            admitted.extend(jobs)
        if kind == 12:
            check(active is None and pending is None and width == 1
                  and jobs == admitted[len(grants):len(grants)+1]
                  and (not grants or "next_decode" in grants[-1]), "overlap or wrong FIFO")
            active = fields[0]
            grants.append(dict(owner=fields[0], grant=seq, chunk_ends=[]))
        elif kind in (1, 2):
            check(active is not None and jobs == [active], "wrong prefill owner")
            offset = len(grants[-1]["chunk_ends"])*2048
            check(offset < prompt_tokens and fields[2] == 2048 and
                  fields[1] == offset + (2048 if kind == 2 else 0), "wrong chunk frontier")
            if kind == 1:
                check(pending is None, "overlapping submissions")
                pending = ("pp", jobs)
                continue
            check(pending == ("pp", jobs), "orphan chunk return")
            pending = None
            grants[-1]["chunk_ends"].append(seq)
        elif kind == 13:
            check(active is not None and pending is None and jobs == [active]
                  and fields[1] == prompt_tokens and len(grants[-1]["chunk_ends"])*2048 == prompt_tokens,
                  "early or foreign release")
            grants[-1]["release"] = seq
            active = None
        elif kind == 3:
            check(active is None and pending is None and grants, "overlap or incomplete resumption")
            pending = ("tg", jobs)
            if "next_decode" in grants[-1]:
                continue
            grant = grants[-1]
            check("release" in grant and grant["release"] < seq and width == len(grants)
                  and set(jobs) == set(admitted[:width]), "overlap or incomplete resumption")
            grant.update(next_decode=seq, width=width)
        elif kind == 4:
            check(active is None and pending == ("tg", jobs), "orphan decode return")
            pending = None
    check(active is None and pending is None and len(admitted) == len(grants) == 8
          and all("next_decode" in g for g in grants), "missing release witness")
    return grants


def probes(remote, review):
    """Probe-only evidence. No phase times enter the quantitative comparison."""
    witnesses = review["probes"]
    check(set(witnesses) == set(ARMS.values()), "probe scope")
    # JSON receipts sort keys. Supply explicit control/candidate order.
    audited = control.audit_probes({k: witnesses[k] for k in ("mtp", "both")})
    check(audited["equal_states"] == audited["equal_logits"] == 8, "different MTP states")
    layouts = {}
    observed = {}
    for arm in ARMS.values():
        trace = witnesses[arm]
        name = f"q2-{arm}-0-probe"
        lines = (remote/(name+".stderr")).read_text().splitlines()
        control.check_decode(lines, review["trials"][name]["counts"])
        layouts[arm] = typed_sections(lines, 128 if arm == "ar" else 135)
        check(trace["gaps"] == [1]*7 and trace["owners"] == 8 and
              len(trace["routes"]) == 32 and max(trace["widths"]) == 8, "wrong owner boundaries")
        observed[arm] = dict(events=trace["records"], owners=trace["owners"], gap_calls=trace["gaps"],
                             intervals=intervals(lines),
                             host_per_chunk=trace["routes"][0], widths=dict(Counter(trace["widths"])),
                             frontiers=trace["frontiers"])
    check(witnesses["ar"]["routes"] == witnesses["both"]["routes"], "AR route differs")
    shared = [state_delta(a, m) for a, m in zip(layouts["ar"], layouts["mtp"], strict=True)]
    check(layouts["mtp"] == layouts["both"] and shared == [127]*8, "typed state mismatch")
    return dict(observed=observed, common_per_user=shared, mtp_cursor=8191,
                empty_predictor_sections=4, equal_logits=8)


def clocks(values, repetitions=6, *, prompt_tokens=8192):
    check(prompt_tokens in (2048, 8192), "unsupported prompt length")
    result = {}
    for phase, tokens in dict(pairs.COUNTS, prefill=8*prompt_tokens).items():
        ns = [row["ns"][phase] for row in values]
        check(len(ns) == repetitions and all(type(t) is int and t > 0 for t in ns), "bad phase clocks")
        rates = [1e9*tokens/t for t in ns]
        result[phase] = dict(rates=rates, pooled=len(ns)*1e9*tokens/sum(ns), median=median(rates),
                             spread_pct=100*(max(rates)/min(rates)-1))
    return result


def compare(left, right):
    delta = {}
    for key in pairs.COUNTS:
        ref, test = left[key], right[key]
        paired = [100*(y/x-1) for x, y in zip(ref["rates"], test["rates"], strict=True)]
        delta[key] = dict(paired_pct=paired, pooled_pct=100*(test["pooled"]/ref["pooled"]-1),
                          disjoint_loss=max(test["rates"]) < min(ref["rates"]) and max(paired) < 0)
    return delta


def service(arm, cohort, *, speculative=None):
    if speculative is None:
        speculative = arm != "ar"
    for sample in cohort:
        advances = sample["calls_by_user"]
        check(sample["name"].split("-")[1] == arm and len(advances) == 8
              and all(0 < n <= 128 for n in advances)
              and max(advances) <= sample["executor_calls"] <= sum(advances)
              and sum(advances) + sample["accepted"] == 1024
              and 0 <= sample["accepted"] <= sample["drafted"]
              and (sample["drafted"] > 0) == speculative, "invalid speculative row accounting")
    calls = sum(s["executor_calls"] for s in cohort)
    rows = sum(sum(s["calls_by_user"]) for s in cohort)
    accepted = sum(s["accepted"] for s in cohort)
    drafted = sum(s["drafted"] for s in cohort)
    elapsed = sum(s["service_ns"] for s in cohort)
    check(elapsed > 0 and all(0 < s["service_ns"] <= s["ns"]["wall"] for s in cohort),
          "invalid service clocks")
    return dict(calls=calls, rows=rows, accepted=accepted, drafted=drafted, service_ns=elapsed,
                ms_per_call=elapsed/1e6/calls, tokens_per_call=len(cohort)*pairs.COUNTS["decode"]/calls)


def summary(trials):
    check(set(ORDERS) == set(map("".join, permutations(ARMS))) and len(ORDERS) == 6, "unbalanced orders")
    check([s["name"] for s in trials] ==
          [f"q2-{ARMS[k]}-{i}-bench" for i, order in enumerate(ORDERS, 1) for k in order],
          "missing or misordered run")
    groups, costs = {}, {}
    for arm in ARMS.values():
        cohort = [s for s in trials if s["arm"] == arm]
        groups[arm] = clocks(cohort)
        costs[arm] = service(arm, cohort)
    for arm in ("mtp", "both"):
        value = costs[arm]
        target = costs["ar"]["service_ns"]
        value.update(break_even_ms=target/1e6/value["calls"],
                     required_cost_cut_pct=100*(1-target/value["service_ns"]))
    effects = {k: compare(groups["ar"], groups[k]) for k in ("mtp", "both")}
    effect = effects["selectors"] = compare(groups["mtp"], groups["both"])
    pp = effect["prefill"]
    return dict(phases=groups, service=costs, effects=effects,
                pp_lead=min(pp["paired_pct"]) > 0 and pp["pooled_pct"] > 1.361,
                tg_within_spread=abs(effect["decode"]["pooled_pct"]) <= 2.160)


def pauses(diagnostic, rows):
    """Time between consecutive calls per user. Shared service may appear in many gaps."""
    count = diagnostic["decode_gaps"]
    ns = diagnostic["decode_gap_ns"]
    service = diagnostic["gap_other_service_ns"]
    check(count == rows-8 and 0 <= service <= ns and diagnostic["blocked_ns"] == 0,
          "unreconciled per-user gaps")
    return dict(count=count, total_ns=ns, other_service_ns=service)


def trial(remote, reference, row, trace):
    name = row["name"]
    _, arm, _, kind = name.split("-")
    check(kind == "bench", "probe included in phase timing")
    log = control.rows(remote, name)
    matched, counts, jobs = pairs.compare_rows(log, reference)
    check(matched == counts == 8 and
          row["outputs"] == [pairs.id_hash(j["output_ids"]) for j in jobs], "changed output or speculation")
    sample, = [e for e in log if e["event"] == "sample"]
    timings = pairs.clocks(sample)
    for key, tokens in pairs.COUNTS.items():
        check(row[key] == 1e9*tokens/timings[key], "wrong phase denominator")
    service = sample["decode_service"]
    check(service == row["decode_service"] and service["calls"] == row["singles"] + row["batches"],
          "unreconciled service")
    widths = trace["widths"]
    check(len(widths) == service["calls"] and sum(widths) == sum(j["decode_calls"] for j in jobs)
          and widths.count(1) == row["singles"], "service topology differs from probe")
    status = read(remote/(name+"-exit.json"))
    check(0 < status["peak_cpu_mc"] <= 100000, "temperature")
    return dict(name=name, arm=arm, ns=timings, service_ns=service["duration_ns"],
                gaps=pauses(sample["diagnostics"], sum(widths)),
                executor_calls=service["calls"], calls_by_user=[j["decode_calls"] for j in jobs],
                accepted=row["accepted"], drafted=row["drafted"], peak_cpu_mc=status["peak_cpu_mc"],
                job_prefill_ns=pairs.prepared_times(jobs), log_sha256=sha(remote/(name+".jsonl")))


def report(evidence):
    scope = evidence/RUN
    remote = scope/"remote"
    previous = evidence/control.RUN
    original = evidence/historical.RUN
    prior = control.report(evidence)
    plan, review, record = release(scope, PLAN, prior["window"])
    base = read(previous/"plan.json")
    check(plan["source_plan"] == control.PLAN and plan["reference_plan_sha256"] ==
          historical.PLAN == sha(original/"plan.json"), "prior plan changed")
    for field in ("model_assets", "tokens_sha256", "boot_id", "cpu_limit_mc", "storage"):
        check(plan[field] == base[field], "wrong "+field)
    check(plan["orders"] == list(ORDERS) and plan["work"] == commands(base, RUN)
          and not plan["assets"] and plan["retained_assets"] == base["assets"]
          and read(remote/"storage.json")["method"] == "retained-CCOB", "incorrect retained workload")
    for key, item in plan["retained_assets"].items():
        check(item["sha256"] == sha(previous/"remote"/key) == prior["binaries"][key]
              and Path(item["path"]).parent.name == control.RUN, "executable changed")
    source = reviewer((previous/"remote/review.py").read_text())
    check(source == (remote/"review.py").read_text(), "altered reviewer")
    namespace = {"__name__": "local_replay"}
    exec(compile(source, "verified-review.py", "exec"), namespace)
    check(review == namespace["review_modes"](remote, PLAN), "review drift")
    check(all(review[k] for k in ("same_logits", "same_mtp_state", "same_outputs", "same_counts")),
          "frontier or output mismatch")
    check(all(plan["expected"]["q2-ar"][k] == plan["expected"]["q2-mtp"][k]
              for k in ("inputs", "outputs")), "different mode references")
    references = {"ar": control.rows(original/"remote", "q2-ar-a-bench"),
                  "mtp": control.rows(previous/"remote", "q2-mtp-a-bench")}
    archive = historical.report(evidence)
    check(archive["matched"] == archive["matching_counts"] == 64, "wrong AR control")
    samples = []
    for step in plan["work"][5:]:
        name = step["name"]
        ref = references["ar" if name.startswith("q2-ar-") else "mtp"]
        samples.append(trial(remote, ref, review["trials"][name], review["probes"][name.split("-")[1]]))
    return dict(window=record, build=control.BUILD, binaries=prior["binaries"], orders=list(ORDERS),
                inputs_sha256=plan["tokens_sha256"], policy="cold-exclusive", probes=probes(remote, review),
                outputs=plan["expected"]["q2-ar"]["outputs"], trials=samples, **summary(samples))


def table(data):
    lines = ["| Eight-user Q2 | Pooled PP | Median PP | Pooled TG | Median TG | Calls per cohort | Mean ms per call |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm, label in (("ar", "AR"), ("mtp", "MTP"), ("both", "MTP + Panel16 and HC")):
        row = [label]
        for phase in ("prefill", "decode"):
            v = data["phases"][arm][phase]
            row.extend([f"{v['pooled']:.2f}", f"{v['median']:.2f}"])
        cost = data["service"][arm]
        row += [f"{cost['calls']/6:g}", f"{cost['ms_per_call']:.2f}"]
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
        check(table(result) in args.check_table.read_text(), "Q2 modes table drift")
    print(table(result) if args.table else json.dumps(result, indent=2, sort_keys=True))
