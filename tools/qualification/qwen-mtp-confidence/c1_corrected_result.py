#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Compare the same corrected requests in eight fresh C1 processes and one C8 cohort."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import struct

from c1_attention import release
import c1_corrected as single
import c8_serial_task_result as cohort
from gdn_quality import oracle, score
from report import check, read, sha

PLAN = "6148e6179537475f98977ca8d047898b610d51d2421e0e63fa61ff0333f2e100"
RUN = "g01-q2-c1-corrected-20261217-r1"
PREVIOUS = "g01-q4-natural-14k-20261217-r1"


def compare_parts(c1, c8, pin):
    check(len(c1) == 128 and c1.keys() == c8.keys() and
          all(c1[k][0] == c8[k][0] for k in c1), "different observer layout")
    check(c1[1, 0][1] == c8[1, 0][1] == pin, "mismatched physical input")
    return [list(k) for k in sorted(c1) if c1[k][1] != c8[k][1]]


def first_difference(a, b):
    """Report one-based output index, accounting for an earlier end of stream."""
    for index, (x, y) in enumerate(zip(a, b), 1):
        if x != y:
            return index
    return min(len(a), len(b))+1 if len(a) != len(b) else None


def stopped_trace(lines, count):
    """A greedy stop has one last decode that publishes no token."""
    events = [list(map(int, s.split()[2:])) for s in lines if s.startswith("G01_HTTP trace ")]
    check(len(events) == 12+2*(count+1), "missing stop or extra decode")
    for i in range(count+1):
        begin, end = events[11+2*i:13+2*i]
        pos = single.WIDTH+i
        emitted = int(i < count)
        check(begin[5:7] == [pos, 1] and end[5:7] == [pos+emitted, emitted], "AR cursor")
    check(events[-1][5:7] == [single.WIDTH+count, 0], "retired cursor")


def report(evidence):
    prior = cohort.report(evidence)
    base = evidence/cohort.RUN/"remote"
    source = read(base/"plan.json")
    scope = evidence/RUN
    remote = scope/"remote"
    plan, review, record = release(scope, PLAN, read(evidence/PREVIOUS/"post-release.json"))
    dest = Path(plan["predecessor_release"]).parent.parent/RUN
    check(plan["source_plan"] == single.SOURCE == cohort.PLAN and
          plan["work"] == single.commands(source, dest) and
          plan["tokens_sha256"] == sha(base/"corrected.json") and
          not plan["assets"] and plan["retained_assets"]["probe"]["sha256"] == prior["probe"],
          "comparison arm drift")
    for field in ("model_assets", "boot_id", "cpu_limit_mc", "storage", "retained_assets"):
        check(plan[field] == source[field], "wrong "+field)
    check(sha(Path(single.__file__)) == plan["review_sha256"] and
          sha(Path(__file__).with_name("gdn_quality.py")) == plan["qualification"]["grader_sha256"]
          and review == single.audit(remote, PLAN), "review or scoring drift")
    _, material, vocab = cohort.inputs(evidence, source, base)
    check(read(remote/"preflight-probe.stdout") == source["retained_assets"]["probe"]["identity"],
          "masked identity")
    key = single.COHORT
    c8 = cohort.control.typed_sections((base/(key+".stderr")).read_text().splitlines(), 128)
    jobs = [r for r in cohort.control.control.rows(base, key) if r["event"] == "job"]
    answers = oracle()
    control = prior["trials"]["corrected"]["ar"]
    rows = {}
    for task, case, ref, job in zip(single.TASKS, material["corrected"]["cases"], c8, jobs, strict=True):
        arm = review["results"][task]
        check(case == task+"-corrected" and [v[2:] for v in arm["calls"]] ==
              [control["host_per_chunk"]]*4, "case or host dispatch mismatch")
        lines = (remote/(task+".stderr")).read_text().splitlines()
        delta = compare_parts(single.parts(lines), ref, arm["input"])
        c1_ids, c8_ids = arm["ids"], job["output_ids"]
        if arm["finish"] == "stop":
            stopped_trace(lines, len(c1_ids))
        hashes = [sha256(struct.pack(f"<{len(ids)}i", *ids)).hexdigest() for ids in (c1_ids, c8_ids)]
        check(hashes[1] == control["output_hashes"][len(rows)], "cohort output order")
        grade = [score(cohort.decode(vocab, ids), answers[case]) for ids in (c1_ids, c8_ids)]
        check(grade[1] == control["grades"][case], "cohort grade drift")
        rows[task] = dict(input_sha256=arm["input"], output_sha256=hashes, differing_sections=delta,
                          logits_equal=arm["logits"] == ref[2, 0][1],
                          tokens=[len(c1_ids), len(c8_ids)], finish=[arm["finish"], job["finish"]],
                          first_difference=first_difference(c1_ids, c8_ids), grade=grade)
    return dict(window=record, cohort=prior["window"], probe=prior["probe"], build=prior["build"],
                order=["C1", "C8"], sections_per_user=128, tasks=rows)


def table(data):
    lines = ["| Corrected Q2 AR task | Matching state sections | Output IDs C1 / C8 | First differing ID position | C1 | C8 |",
             "| --- | ---: | ---: | ---: | --- | --- |"]
    for task in single.TASKS:
        row = data["tasks"][task]
        same = 128-len(row["differing_sections"])
        values = [task, f"{same}/128", " / ".join(map(str, row["tokens"])),
                  str(row["first_difference"] or "none"), *row["grade"]]
        lines.append("| " + " | ".join(values) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    data = report(args.evidence)
    if args.check_table:
        check(args.check_table.read_text().count(table(data)) == 1, "task table drift")
    print(table(data) if args.table else json.dumps(data, sort_keys=True, indent=2))
