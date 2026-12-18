#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile automatic RAM suffix work with the same users' cold C8 task probes."""
import argparse
from collections import Counter
import json
from pathlib import Path

from c1_attention import release
from c8_ram_driver import archived_source, driver
import c8_ram_review as audit
from c8_serial_compare import typed_sections
import c8_serial_task_result as cold
from gdn_quality import oracle, score
from report import check, read, sha

PLAN = "9f61c46d5270276a3737a7ad682916de921bb1f5026dcd5afabf007a4d365847"
RUN = "g01-q2-c8-mixed-ram-20261217-r1"
ARMS = ("ar", "mtp", "prompt")


def trace(lines, jobs):
    """Match complete cold grants, applied restores, actual dispatches and output credits."""
    serial, owner, pending, route = 0, None, None, None
    ids, streams, chunks, applies, reused, retired = [], {}, {}, {}, set(), set()
    routes, widths, starts, suffixes = [], [], [], []
    gaps = []
    replay = False
    for line in lines:
        if line.startswith("G01_RAM replay "):
            check(len(retired) == 8 and not owner and not pending and not replay, "early reuse")
            replay = True
        if line.startswith("G01_CHUNK "):
            end, status, *calls = map(int, line.split()[1:])
            check(status == 0 and pending and pending[0] == 1 and pending[2] == end and
                  route is None and len(calls) == 4 and min(calls) >= 0, "orphan dispatch")
            route = calls
        if not line.startswith("G01_HTTP trace "):
            continue
        seq, kind, status, n, *fields = map(int, line.split()[2:])
        serial += 1
        keys = tuple(fields[::4])
        check(seq == serial and status == 0 and 1 <= n <= 8 and len(fields) == 4*n
              and len(set(keys)) == n and min(keys) > 0 and not any(fields[3::4]), "loss or failure")
        key, pos, size = fields[:3]
        if kind == 0:
            check(n == 1 and key not in streams and replay == (len(ids) >= 8), "admission")
            ids.append(key)
            streams[key] = [0, 0, False]  # returned tokens, executor calls, empty stop
            chunks[key] = 0
            continue
        check(all(k in streams and k not in retired for k in keys), "unknown or retired job")
        check(n == 1 or kind in (3, 4), "non-decode batch")
        start = 6144 if replay else 0
        if kind in (7, 9):
            check(not pending, "overlapping state operation")
            pending = (kind, key)
        elif kind in (8, 10):
            check(pending == (kind-1, key), "state operation mismatch")
            pending = None
            if kind == 10:
                check(key not in applies and pos == size == start, "wrong restore")
                applies[key] = seq
        elif kind == 14:
            check(replay and key not in reused and key in applies and pos == size == start
                  and not chunks[key], "unconfirmed cache exemption")
            reused.add(key)
        elif kind == 12:
            check(not owner and not pending and not replay and key in applies and pos == 0
                  and key == ids[len(starts)], "unexpected cold owner")
            starts.append(key)
            owner = key
        elif kind == 13:
            check(owner == key and pos == 6144 and chunks[key] == 3 and not pending, "early release")
            owner = None
        elif kind == 1:
            check((key in reused and not owner) if replay else owner == key, "prefill overlap")
            check(not pending and size == 2048 and pos == start+2048*chunks[key], "prefix replay")
            if replay:
                gaps.append(0)
            pending = (1, key, pos+size)
        elif kind == 2:
            check(pending == (1, key, pos) and size == 2048 and route is not None, "unfinished chunk")
            chunks[key] += 1
            if replay:
                suffixes.append(key)
            routes.append(route)
            pending = route = None
        elif kind == 3:
            check(not owner and not pending, "decode inside prefill")
            if replay:
                check(gaps and len(gaps) == len(suffixes), "decode before suffix completion")
                gaps[-1] += 1
            limit = 8192 if replay else 6144
            for k, position, credit in zip(keys, fields[1::4], fields[2::4], strict=True):
                count, _, empty = streams[k]
                check(chunks[k] == (1 if replay else 3) and not empty and credit > 0
                      and position == limit+count, "invalid decode begin")
            widths.append(n)
            pending = (3, keys, fields[1::4], fields[2::4])
        elif kind == 4:
            check(pending and pending[:2] == (3, keys), "decode mismatch")
            for i, k in enumerate(keys):
                advance = fields[4*i+2]
                check(0 <= advance <= pending[3][i] and fields[4*i+1] == pending[2][i]+advance,
                      "invalid decode credit")
                streams[k][0] += advance
                streams[k][1] += 1
                streams[k][2] = not advance
            pending = None
        elif kind == 11:
            count, calls, empty = streams[key]
            row = jobs[ids.index(key)]
            check(count == row["output_tokens"] and calls == row["decode_calls"]
                  and (not empty or row["finish"] == "stop"), "retirement mismatch")
            retired.add(key)
        else:
            check(kind in (5, 6), "unknown scheduler event")
    check(len(ids) == len(retired) == len(applies) == len(jobs) == 16 and len(routes) == 32
          and not owner and not pending and not route and starts == ids[:8]
          and reused == set(ids[8:]) == set(suffixes)
          and list(chunks.values()) == [3]*8+[1]*8, "incomplete run")
    return dict(records=serial, cold=starts, restored=ids[8:], suffixes=suffixes, gaps=gaps[:-1],
                widths=dict(Counter(widths)),
                seed_routes=routes[:24], suffix_routes=routes[24:])


def compare(remote, original, name, inputs, vocab, reviewed):
    _, arm, group, _ = name.split("-")
    lines = (remote/(name+".stderr")).read_text().splitlines()
    ref = (original/(name+".stderr")).read_text().splitlines()
    jobs = [r for r in cold.control.control.rows(remote, name) if r["event"] == "job"]
    baseline = [r for r in cold.control.control.rows(original, name) if r["event"] == "job"]
    witness = trace(lines, jobs)
    sections = 128 if arm == "ar" else 135
    captures = dict(zip(witness["suffixes"], typed_sections(lines, sections), strict=True))
    warmed = [captures[k] for k in witness["restored"]]
    initial = typed_sections(ref, sections)
    cases = inputs[group]["cases"]
    expected = oracle()
    results = {}
    for key, job, prior, recorded, actual, before in zip(
            cases, jobs[8:], baseline, reviewed, warmed, initial, strict=True):
        check((recorded["cached"], recorded["computed"], recorded["calls"]) == (6144, 2048, 1)
              and job["cache_restore_ns"] > 0, "missing measured RAM restore")
        ids = job["output_ids"]
        check(actual.keys() == before.keys(), "layout change")
        changed = [list(k) for k in sorted(actual) if actual[k] != before[k]]
        results[key] = dict(**recorded, restore_ns=job["cache_restore_ns"],
                            same_ids=ids == prior["output_ids"], same_finish=job["finish"] == prior["finish"],
                            changed=changed, grade=score(cold.decode(vocab, ids), expected[key]))
    return dict(trace=witness, tasks=results)


def report(evidence):
    source = cold.report(evidence)
    scope, original = evidence/RUN, evidence/cold.RUN/"remote"
    remote = scope/"remote"
    plan, review, record = release(scope, PLAN, source["window"])
    base = read(original/"plan.json")
    check(plan["source_plan"] == cold.PLAN and plan["assets"]["probe"]["identity"] ==
          base["retained_assets"]["probe"]["identity"], "different build identity")
    for field in ("model_assets", "tokens_sha256", "boot_id", "cpu_limit_mc", "storage"):
        check(plan[field] == base[field], "unexpected "+field)
    check(sha(Path(audit.__file__)) == sha(remote/"review.py")
          and audit.review(remote, PLAN) == review, "review replay")
    driver_path = scope / "driver.c"
    retained_driver = driver_path.read_bytes()
    check(sha(driver_path) == plan["qualification"]["driver_sha256"]
          and driver(archived_source(retained_driver)) == retained_driver, "driver mismatch")
    old = evidence/cold.control.control.RUN
    packed = read(scope/"probe-compact.json")
    check(sha(scope/"observer.c") == sha(old/"observer.c") == plan["qualification"]["observer_sha256"]
          and packed["objects"] == read(old/"probe-compact.json")["objects"] and len(packed["objects"]) == 47
          and packed["sha256"] == plan["assets"]["probe"]["sha256"], "changed capture or image")
    _, material, vocab = cold.inputs(evidence, plan, remote)
    trials = {}
    for group in cold.GROUPS:
        trials[group] = {}
        for arm in ARMS:
            name = f"q2-{arm}-{group}-probe"
            trials[group][arm] = compare(remote, original, name, material, vocab, review["trials"][name])
    return dict(build=source["build"], probe=packed["sha256"], window=record, inputs=material, trials=trials)


def table(data):
    lines = ["| Q2 C8 RAM | Restored IDs | New IDs | States matching cold | Streams matching cold | Direct | Corrected |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm, label in zip(ARMS, ("AR", "MTP", "MTP + prompt"), strict=True):
        groups = [list(data["trials"][g][arm]["tasks"].values()) for g in cold.GROUPS]
        tasks = groups[0]+groups[1]
        scores = [str(sum(t["grade"] == "pass" for t in group))+"/8" for group in groups]
        states = sum(not t["changed"] for t in tasks)
        matches = sum(t["same_ids"] and t["same_finish"] for t in tasks)
        row = [label, str(sum(t["cached"] for t in tasks)), str(sum(t["computed"] for t in tasks)),
               f"{states}/16", f"{matches}/16", *scores]
        lines.append("| " + " | ".join(row) + " |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    data = report(args.evidence)
    if args.check_table:
        check(args.check_table.read_text().count(table(data)) == 1, "RAM table drift")
    print(table(data) if args.table else json.dumps(data, sort_keys=True, indent=2))
