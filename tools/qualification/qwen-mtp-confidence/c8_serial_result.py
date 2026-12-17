#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the eight-user Q2 prefill screen without using probe timings."""
import argparse
import json
from pathlib import Path

import c8_factorial as factorial
import c8_pairs
import c8_serial
import c8_serial_probe
from c1_attention import release
from report import check, read, sha

PLAN = "abe1747527c3b7f6bb4620d8beb118e57f332218992d9cfbf9a4b218f06cbffa"
RUN = "g01-q2-c8-serial-20261217-r1"
BUILD = "c3e7edde69f5516dd0bd749eff00e655bd50897d"
PREVIOUS = dict(strong_sha256="6003731dc1ec9baedb0d617b44e278a8c15ddf336d386ff5192da359e8c72dc9",
                release_sha256="9fc8c36f13f07a52d02c23b383fc42c0c2b3c30dae3a48b0e4847112483d5709")


def workload(reference, plan):
    """Match the original timed commands, plus two separately linked probes."""
    expected = reference["expected"]["q2-mtp"]
    identity = dict(expected["identity"], scheduler_policy="cold-exclusive")
    check(plan["expected"] == {"q2-mtp": dict(expected, identity=identity)}, "wrong reference")
    steps = plan["work"]
    # Reuse the original four-way mask and physical corpus checks. Only the
    # scheduling field of the historical identity is intentionally different.
    factorial.controls(reference, dict(plan, work=steps[:1]+steps[4:], expected=reference["expected"]))
    for step, original in zip(steps[1:4], (steps[0], steps[4], steps[6]), strict=True):
        name = original["name"].replace("-bench", "-probe")
        argv = original["argv"].copy()
        argv[0] = str(Path(argv[0]).with_name("probe"))
        if "--output" in argv:
            i = argv.index("--output")+1
            argv[i] = str(Path(argv[i]).with_name(name+".jsonl"))
        check(step == dict(original, name=name, argv=argv), "unmatched probe")
    check(all(a["identity"]["build_id"] == BUILD for a in plan["assets"].values()), "build mismatch")


def audit_probes(probes):
    left, right = probes.values()
    for t in (left, right):
        check(t["owners"] == 8 and len(t["routes"]) == 32 and len(t["frontiers"]) == 8
              and len(t["gaps"]) == 7 and min(t["gaps"]) > 0 and max(t["widths"]) == 8,
              "missing exclusive intervals")
    check(all(r == [0, 46, 0, 0] for r in left["routes"]), "unexpected baseline")
    check(all(r == [36, 0, 46, 46] for r in right["routes"]), "wrong optimized dispatch")
    pairs = list(zip(left["frontiers"], right["frontiers"], strict=True))
    summary = {}
    for key, t in probes.items():
        summary[key] = dict(records=t["records"], owners=t["owners"], gap_calls=t["gaps"],
                            peak_width=max(t["widths"]), decode_calls=len(t["widths"]),
                            decode_rows=sum(t["widths"]), chunks=len(t["routes"]),
                            host_returns=[sum(v) for v in zip(*t["routes"], strict=True)],
                            frontiers=t["frontiers"])
    return dict(observed=summary,
                equal_states=sum(a["state_sha256"] == b["state_sha256"] for a, b in pairs),
                equal_logits=sum(a["logits"] == b["logits"] for a, b in pairs))


def check_decode(lines, counts):
    """Reconcile every decode row, reservation and emitted position with its user."""
    jobs = {}
    released = []
    awaiting_batch = False
    for line in lines:
        if not line.startswith("G01_HTTP trace "):
            continue
        _, kind, _, n, *fields = map(int, line.split()[2:])
        if kind == 0:
            jobs[fields[0]] = [8192, 0, 0]
        elif kind == 13:
            check(not awaiting_batch, "missing decode between prompts")
            released.append(fields[0])
            awaiting_batch = True
        elif kind in (3, 4):
            if kind == 3 and awaiting_batch:
                check(sorted(fields[::4]) == sorted(released), "missing eligible decode row")
                awaiting_batch = False
            for i in range(n):
                job, pos, size, _ = fields[4*i:4*i+4]
                last, calls, credit = jobs[job]
                if kind == 3:
                    check(credit == 0 and pos == last and size > 0, "wrong initial decode position")
                    jobs[job] = [pos, calls+1, size]
                else:
                    check(0 < size <= credit and pos == last+size, "wrong decode advance or credit")
                    jobs[job] = [pos, calls, 0]
    check(not awaiting_batch and len(counts) == 8 and
          list(jobs.values()) == [[8320, row[0], 0] for row in counts], "wrong decode population")


def rows(remote, name):
    return [json.loads(row) for row in (remote/(name+".jsonl")).read_bytes().splitlines()]


def trials(remote, reference, review):
    base = rows(remote, factorial.NAMES[0])
    old = rows(reference, factorial.NAMES[0])
    match = []
    for name in factorial.NAMES:
        log = rows(remote, name)
        equal, drafts, jobs = c8_pairs.compare_rows(log, base)
        original, original_counts, _ = c8_pairs.compare_rows(log, old)
        trial = review["trials"][name]
        check(trial["outputs"] == [c8_pairs.id_hash(j["output_ids"]) for j in jobs], "output hash")
        sample, = [event for event in log if event["event"] == "sample"]
        times = c8_pairs.clocks(sample)
        for key, count in c8_pairs.COUNTS.items():
            check(trial[key] == count*1e9/times[key], "wrong phase denominator")
        status = read(remote/(name+"-exit.json"))
        match.append(dict(name=name, logical="q2-mtp", arm="bench", ns=times, identical=equal,
                          matching_counts=drafts, fair_outputs=original, fair_counts=original_counts,
                          peak_cpu_mc=status["peak_cpu_mc"], outputs=trial["outputs"],
                          job_prefill_ns=c8_pairs.prepared_times(jobs),
                          executor_calls=trial["singles"] + trial["batches"],
                          calls_by_user=[j["decode_calls"] for j in jobs],
                          accepted=trial["accepted"], drafted=trial["drafted"],
                          scalar_attention=trial["dispatch"], log_sha256=sha(remote/(name+".jsonl"))))
    return match


def report(evidence):
    scope, old = evidence/RUN, evidence/factorial.RUN
    remote = scope/"remote"
    plan, review, record = release(scope, PLAN, PREVIOUS)
    previous = read(old/"plan.json")
    check(sha(old/"plan.json") == factorial.PLAN == plan["source_plan"] and
          sha(old/"review.py") == previous["review_sha256"], "reference mismatch")
    factorial.report(evidence)
    workload(previous, plan)
    check(sha(scope/"proof.json") == plan["build_receipt_sha256"] and
          (scope/"observer.c").read_text() == c8_serial_probe.source(), "build proof")
    proof = read(scope/"proof.json")
    for kind in ("bench", "probe"):
        check(proof[kind]["objects"] == 47 and proof["sha256"][kind] == plan["assets"][kind]["sha256"],
              "device receipt")
    check(sha(scope/"observer.c") == proof["sha256"]["observer"]
          and proof["source"] == BUILD, "changed probe or source")
    source = c8_serial.reviewer((old/"review.py").read_text())
    check(source == (remote/"review.py").read_text(), "review implementation drift")
    namespace = {"__name__": "local_replay"}
    exec(compile(source, "verified-review.py", "exec"), namespace)
    check(review == namespace["review_serial"](remote, PLAN), "review drift")
    diagnostic = audit_probes(review["probes"])
    for name in review["probes"]:
        check_decode((remote/(name+".stderr")).read_text().splitlines(), review["trials"][name]["counts"])
    check(review["same_state"] and review["same_counts"] and review["same_outputs"],
          "frontier, output or speculation changed")
    measured = trials(remote, old/"remote", review)
    return dict(window=record, build=BUILD, binaries=proof["sha256"], policy="cold-exclusive",
                inputs_sha256=plan["tokens_sha256"], probes=diagnostic, trials=measured,
                fair_matched=sum(v["fair_outputs"] for v in measured),
                fair_counts=sum(v["fair_counts"] for v in measured), **factorial.summarize(measured))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    result = report(args.evidence)
    if args.check_table:
        check(factorial.table(result) in args.check_table.read_text(), "serial switch table drift")
    print(factorial.table(result) if args.table else json.dumps(result, indent=2, sort_keys=True))
