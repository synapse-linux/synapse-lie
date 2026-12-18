#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile C8 cold turns, output frontiers and the last users to finish."""
import argparse
import json
from pathlib import Path
from statistics import median

import c8_down16_clocks as clocks
from c8_serial_compare import intervals
from c8_width_probe import costs
from c8_width_result import verify_transition
from report import check, sha

USERS = list(range(1, 9))
PP, TG = 8192, 128
LEVELS = (64, 96, 112, 120, 124, 128)


def counts(jobs):
    check([j["user"] for j in jobs] == list(range(8)), "unexpected job order")
    return [[j["decode_calls"], j["mtp_drafted_tokens"], j["mtp_accepted_tokens"]] for j in jobs]


def batches(lines, mtp):
    """Match the trace IDs to the fixed, zero-cache physical cohort."""
    grants = intervals(lines)
    check([g["owner"] for g in grants] == USERS, "unexpected prompt order")
    cursor = [PP]*8
    retired = set()
    began = None
    released = 0
    calls = []
    vector_drafts = [0]*8
    for line in lines:
        if not line.startswith("G01_HTTP trace "):
            continue
        _, kind, _, width, *fields = map(int, line.split()[2:])
        users, positions, units = fields[::4], fields[1::4], fields[2::4]
        check(not any(fields[3::4]), "nonzero row flags")
        if kind == 12:
            check(len(calls) == released, "expected one batch between cold turns")
        elif kind == 13:
            released += 1
        elif kind == 3:
            active = [u for u in USERS[:released] if cursor[u-1] < PP+TG]
            check(users == active and positions == [cursor[u-1] for u in users],
                  "skipped, reordered or advanced user")
            check(all(0 < c <= min(8 if mtp else 1, PP+TG-p)
                      for p, c in zip(positions, units, strict=True)), "invalid credit")
            # A solo credit alone says nothing about speculation.
            if mtp and width > 1:
                for u, c in zip(users, units, strict=True):
                    vector_drafts[u-1] += int(c > 1)
            began = users, units
        elif kind == 4:
            check(began and began[0] == users, "unmatched return")
            for u, p, n, c in zip(users, positions, units, began[1], strict=True):
                check(0 < n <= min(2, c) and p == cursor[u-1]+n, "invalid emission")
                cursor[u-1] = p
            calls.append((tuple(users), tuple(units)))
            began = None
        elif kind == 11:
            check(width == 1 and users[0] in USERS and users[0] not in retired
                  and positions == [PP+TG] and cursor[users[0]-1] == PP+TG, "invalid retirement")
            retired.add(users[0])
        else:
            check(kind in (0, 1, 2), "unexpected event")
    check(retired == set(USERS), "missing retirement")
    return calls, grants, vector_drafts


def progress(calls, durations, totals):
    """Compare equal minimum user progress. Report every extra ID already emitted."""
    emitted, rows, accepted = [0]*8, [0]*8, [0]*8
    service = 0
    first = None
    checkpoints, finishes, population = [], [], {}
    for number, ((users, tokens), dt) in enumerate(zip(calls, durations, strict=True), 1):
        service += dt
        for u, n in zip(users, tokens, strict=True):
            emitted[u-1] += n
            rows[u-1] += 1
            accepted[u-1] += n-1
            if emitted[u-1] == TG:
                finishes.append(dict(user=u, call=number, service_ns=service))
        population[sum(emitted)] = dict(call=number, width=len(users), emitted=emitted.copy(),
                                        service_ns=service)
        if first is None and finishes:
            first = dict(call=number, service_ns=service, remaining=[TG-v for v in emitted],
                         accepted=accepted.copy())
        if len(checkpoints) < len(LEVELS) and min(emitted) >= LEVELS[len(checkpoints)]:
            checkpoints.append(dict(min_tokens=LEVELS[len(checkpoints)], call=number,
                                    emitted=emitted.copy(), service_ns=service))
    check(emitted == [TG]*8 and len(finishes) == 8 and len(checkpoints) == len(LEVELS)
          and all([c, a] == [r, t] and 0 <= t <= d <= c
                  for (c, d, a), r, t in zip(totals, rows, accepted, strict=True)),
          "incomplete output or different draft ledger")
    tail = calls[first["call"]:]
    singles = [i for i in range(first["call"], len(calls)) if len(calls[i][0]) == 1]
    return population, dict(frontiers=checkpoints, finished=finishes, first_finish=first,
                drain=dict(calls=len(tail), tokens=sum(first["remaining"]),
                           accepted=[a-b for a, b in zip(accepted, first["accepted"], strict=True)],
                           service_ns=service-first["service_ns"], single_calls=len(singles),
                           single_tokens=sum(sum(calls[i][1]) for i in singles),
                           single_service_ns=sum(durations[i] for i in singles)))

def load(path):
    events = [json.loads(row) for row in path.read_bytes().splitlines()]
    jobs = [e for e in events if e["event"] == "job"]
    sample, = [e for e in events if e["event"] == "sample"]
    check(all(j["output_tokens"] == len(j["output_ids"]) == TG for j in jobs), "wrong TG")
    return jobs, sample["decode_service"]


def completion(jobs):
    """Durations have per-user submission origins. Never call this a batch clock."""
    elapsed = [j["total_ns"] for j in jobs]
    check(all(0 < j["first_token_ns"] <= j["total_ns"] for j in jobs), "invalid duration")
    order = sorted(USERS, key=lambda u: elapsed[u-1])
    return dict(order=order, duration_ns=elapsed, spread_ns=max(elapsed)-min(elapsed),
                last_gap_ns=max(elapsed)-elapsed[order[-2]-1])


def diagnostic(path, jobs, service, mtp, narrow):
    lines = path.read_text().splitlines()
    calls, grants, vector_drafts = batches(lines, mtp)
    if mtp:
        # Bind the derived vector counts to actual verifier target widths.
        verify_transition(lines, narrow)
    solo_drafts = [j["mtp_drafted_tokens"]-n for j, n in zip(jobs, vector_drafts, strict=True)]
    check(solo_drafts == ([0, 0, 0, 0, 4, 0, 0, 0] if mtp else [0]*8),
          "unreconciled singleton proposals")
    parts = costs(lines, jobs, service)
    durations = [ns for phase in ("start", "full", "tail") for _, _, ns in parts[phase]]
    population, data = progress(calls, durations, counts(jobs))
    return calls, population, dict(trace_sha256=sha(path), jobs_sha256=sha(path.with_suffix(".jsonl")),
                       cold_turns=len(grants), chunks=sum(len(g["chunk_ends"]) for g in grants),
                       next_widths=[g["width"] for g in grants], solo_drafts=solo_drafts,
                       counts=counts(jobs), **data)


def report(evidence):
    ordinary = clocks.report(evidence)
    base, joined = clocks.historical, clocks.gate
    plans = {p.RUN: p.PLAN for p in (base, joined, clocks)}
    probes = [(base.RUN, f"q2-{arm}-0-probe") for arm in ("ar", "mtp", "mtpnarrow")]
    probes += [(joined.RUN, f"q2-mtpnarrow-{i}-probe") for i in (0, 1)]
    reference, traces, unwrapped, populations = {}, {}, {}, {}
    for run, key in probes:
        path = evidence/run/"remote"/(key+".jsonl")
        jobs, service = load(path)
        mtp = "mtp" in key
        calls, population, data = diagnostic(path.with_suffix(".stderr"), jobs, service,
                                             mtp, "narrow" in key)
        if run == base.RUN:
            populations[key] = population
        outputs = [j["output_ids"] for j in jobs]
        check(reference.setdefault("outputs", outputs) == outputs and
              reference.setdefault(mtp, (calls, counts(jobs))) == (calls, counts(jobs)),
              "different probe outputs, membership or draft ledger")
        traces[run+"/"+key] = data
    # Only compare whole batches within the original diagnostic build.
    # Equal aggregate counts do not guarantee identical per-user progress.
    shared = sorted(set.intersection(*(set(p) for p in populations.values())))
    check(shared[-1] == TG*8, "missing common endpoint")
    matched = [dict(tokens=n, arms={key: p[n] for key, p in populations.items()})
               for n in shared if n >= 7*TG]
    for row in ordinary["trials"]:
        key = row["name"]
        path = evidence/clocks.RUN/"remote"/(key+".jsonl")
        jobs, service = load(path)
        check(sha(path) == row["sha256"] and service["duration_ns"] == row["service_ns"]
              and counts(jobs) == reference["mtp" in key][1]
              and [j["output_ids"] for j in jobs] == reference["outputs"],
              "ordinary output or ledger mismatch")
        unwrapped[key] = completion(jobs)
    medians = {}
    for arm in clocks.ARMS:
        group = [v for k, v in unwrapped.items() if k.split("-")[1] == arm]
        medians[arm] = {k: median(r[k] for r in group) for k in ("spread_ns", "last_gap_ns")}
    return dict(plans=plans, input_sha256=ordinary["tokens_sha256"], traced=traces,
                common_late_counts=matched, ordinary=unwrapped, median_duration_differences=medians)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(report(parser.parse_args().evidence), indent=2, sort_keys=True))
