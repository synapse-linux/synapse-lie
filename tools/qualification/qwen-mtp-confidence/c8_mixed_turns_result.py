#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile each restored suffix and cold peer with its original full-prompt run."""
import argparse
import json
from pathlib import Path

from c1_attention import release
import c8_integrated_result as integrated
import c8_mixed_turns as mixed
import c8_ram_result as ram
import c8_serial_result as first
from c8_serial_compare import typed_sections
import c8_serial_task_result as cold
from gdn_quality import oracle, score
from report import check, read, sha

RUN = "g01-q2-c8-mixed-turns-20261217-r1"
PLAN = "8eab1665484cd6ea0dce5cd41819a0c00aae1e993a7a952e5350a73205827fda"


def align(trace, states):
    """Admission order determines user index. Capture order follows prompt completion."""
    completed = trace["order"][4:]
    users = trace["users"]
    check(len(users) == len(completed) == len(set(users)) == 8 and set(users) == set(completed)
          and trace["grants"][4:] == users[1::2]
          and sorted(trace["restored"]) == sorted(users[::2]), "wrong prompt ownership")
    by_id = dict(zip(completed, states, strict=True))
    return [by_id[k] for k in users]


def intervals(lines, trace):
    """Reconstruct turns by job independently of the reviewer's running owner."""
    records = [tuple(map(int, line.split()[2:])) for line in lines if line.startswith("G01_HTTP trace ")]
    check([r[0] for r in records] == list(range(1, trace["records"]+1)), "incomplete event sequence")
    starts = [(r[0], r[4]) for r in records if r[1] == 1]
    batches = [(r[0], r[3]) for r in records if r[1] == 3]
    result = []
    for key in trace["users"]:
        def events(kind):
            return [r[0] for r in records if r[1] == kind and r[4] == key]

        suffix = key in trace["restored"]
        grant, = events(14 if suffix else 12)
        begin, end = events(1), events(2)
        check(len(begin) == len(end) == (3 if suffix else 4) and grant < begin[0]
              and all(a < b for a, b in zip(begin, end, strict=True))
              and all(a < b for a, b in zip(end[:-1], begin[1:], strict=True)), "chunk timeline")
        if suffix:
            left, right = begin[0], end[-1]
        else:
            left = grant
            right, = events(13)
            check(right > end[-1], "early cold release")
        check([k for n, k in starts if left <= n <= right] == [key]*len(begin), "nested prefill")
        gaps = [(n, width) for n, width in batches if left < n < right]
        check(not gaps or (suffix and all(any(a < n < b for a, b in zip(end[:-1], begin[1:], strict=True))
                                          for n, _ in gaps)), "unexpected decode start")
        result.append(dict(user=key, restored=suffix, grant=grant, begin=begin, end=end,
                           last=right, decode_between=gaps))
    result.sort(key=lambda t: t["begin"][0])
    check(all(a["last"] < b["begin"][0] for a, b in zip(result[:-1], result[1:], strict=True))
          and [t["user"] for t in result] == trace["order"][4:]
          and sum(len(t["decode_between"]) for t in result) == trace["suffix_decode_batches"],
          "overlap or different decode count")
    return result


def compare(remote, original, name, cases, vocab, reviewed):
    _, arm, group, _ = name.split("-")
    prior = f"q2-{'ar' if arm == 'ar' else 'combined'}-{group}-probe"
    count = 128 if arm == "ar" else 135
    trace = reviewed["trace"]
    lines = (remote/(name+".stderr")).read_text().splitlines()
    before = (original/(prior+".stderr")).read_text().splitlines()
    captures = align(trace, typed_sections(lines, count))
    ref = typed_sections(before, count)
    jobs = [r for r in first.rows(remote, name) if r["event"] == "job"][4:]
    controls = [r for r in first.rows(original, prior) if r["event"] == "job"]
    expected = oracle()
    result = {}
    for key, row, job, old, now, initial in zip(
            cases, reviewed["rows"], jobs, controls, captures, ref, strict=True):
        check(now.keys() == initial.keys() and old["user"] == job["user"]
              and old["prompt_tokens"] == job["prompt_tokens"] and not old["cached_tokens"],
              "incompatible cold control")
        ids = job["output_ids"]
        result[key] = dict(**row, restore_ns=job["cache_restore_ns"],
                           changed=[list(k) for k in sorted(now) if now[k] != initial[k]],
                           same_ids=ids == old["output_ids"], same_finish=job["finish"] == old["finish"],
                           grade=score(cold.decode(vocab, ids), expected[key]),
                           cold_grade=score(cold.decode(vocab, old["output_ids"]), expected[key]))
    return dict(trace=trace, intervals=intervals(lines, trace), tasks=result,
                trace_sha256=sha(remote/(name+".stderr")),
                log_sha256=sha(remote/(name+".jsonl")), reference=prior)


def report(evidence):
    source = integrated.report(evidence)
    scope, base, seed = evidence/RUN, evidence/integrated.RUN, evidence/ram.RUN
    remote = scope/"remote"
    plan, review, record = release(scope, PLAN, source["window"])
    reference = read(base/"plan.json")
    prior = read(seed/"plan.json")
    probe = plan["assets"]["probe"]
    check(plan["reference_plan_sha256"] == sha(base/"plan.json") == integrated.PLAN
          and plan["source_plan"] == sha(seed/"plan.json") == ram.PLAN
          and not plan["rehearsal"] and plan["work"] == mixed.commands(prior, probe["path"]),
          "unsealed diagnostic")
    for key in ("model_assets", "boot_id", "cpu_limit_mc", "storage"):
        check(plan[key] == reference[key] == prior[key], "unexpected "+key)
    check(plan["tokens_sha256"] == prior["tokens_sha256"] and plan["expected"] == prior["expected"]
          and probe["identity"] == reference["assets"]["probe"]["identity"], "different build or controls")
    pin = read(scope/"probe-compact.json")
    check(pin["objects"] == read(base/"probe-compact.json")["objects"] and len(pin["objects"]) == 47
          and pin["sha256"] == probe["sha256"] and sha(scope/"probe-compact.json") == plan["build_receipt_sha256"]
          and sha(base/"same-code.log") == plan["isa_receipt_sha256"], "changed images")
    driver_path = scope / "driver.c"
    retained_driver = driver_path.read_bytes()
    check(sha(driver_path) == plan["qualification"]["driver_sha256"]
          and mixed.driver(mixed.archived_source(retained_driver)) == retained_driver
          and sha(scope/"observer.c") == sha(base/"observer.c") == plan["qualification"]["observer_sha256"],
          "changed capture or driver")
    code = mixed.reviewer()
    check(code == (remote/"review.py").read_text(), "altered reviewer")
    namespace = {"__name__": "local_replay"}
    exec(compile(code, "verified-review.py", "exec"), namespace)
    check(review == namespace["review"](remote, PLAN), "review mismatch")
    _, material, vocab = cold.inputs(evidence, plan, remote)
    original = evidence/cold.RUN/"remote"
    check(sha(original/"plan.json") == cold.PLAN, "unsealed cold tasks")
    trials = {}
    for group in cold.GROUPS:
        trials[group] = {}
        for arm in ("ar", "mtp"):
            name = f"q2-{arm}-{group}-probe"
            trials[group][arm] = compare(remote, original, name, material[group]["cases"], vocab,
                                         review["trials"][name])
    return dict(build=integrated.BUILD, probe=pin["sha256"], window=record, inputs=material,
                reference=cold.PLAN, trials=trials)


def table(data):
    lines = ["| Mixed Q2 C8 | Cold turns | RAM suffixes | Chunks | States matching cold | Streams matching cold | Direct | Corrected |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm in ("ar", "mtp"):
        groups = [list(data["trials"][g][arm]["tasks"].values()) for g in cold.GROUPS]
        tasks = groups[0]+groups[1]
        restored = sum(t["cached"] > 0 for t in tasks)
        states = sum(not t["changed"] for t in tasks)
        streams = sum(t["same_ids"] and t["same_finish"] for t in tasks)
        row = [arm.upper(), str(len(tasks)-restored), str(restored), str(sum(t["calls"] for t in tasks)),
               f"{states}/16", f"{streams}/16"]
        row.extend(str(sum(t["grade"] == "pass" for t in group))+"/8" for group in groups)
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
        check(table(result) in args.check_table.read_text(), "mixed C8 table drift")
    print(table(result) if args.table else json.dumps(result, indent=2, sort_keys=True))
