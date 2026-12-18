#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay private Spark HTTP receipts. No server, network or GPU required."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from c8_http_turns import fixture
from c8_http_turns_result import calls
from c8_http_turns_review import events, replies, require, schedule
from spark_release import digest, release


def streams(lines, width):
    """Match by complete physical prompt. The six peers can arrive in any order."""
    by_job, emitted, advances = {}, defaultdict(list), Counter()
    begins = []
    active = set()
    for _, _, kind, status, rows in events(lines):
        if width == 1:
            job = rows[0][0]
            require(not status and len(rows) == 1 and kind not in (7, 8, 9, 10, 14),
                    "single reference reused a cache or failed")
            if kind == 0:
                require(not active, "concurrent reference")
                active.add(job)
            require(active == {job}, "unexpected single-session job")
            if kind == 11:
                active.remove(job)
        if kind == 1:
            job, pos, size, _ = rows[0]
            begins.append((job, pos+size))
        elif kind == 4:
            for job, _, n, _ in rows:
                advances[job] += n
    require(not active, "reference did not drain")
    inputs = [list(map(int, row.split()[1:])) for row in lines if row.startswith("G01_INPUT ")]
    for (job, frontier), (count, *tokens) in zip(begins, inputs, strict=True):
        prefix = by_job.get(job, [])
        require(frontier == count == len(tokens) and tokens[:len(prefix)] == prefix, "prefix mismatch")
        by_job[job] = tokens
    if width == 8:
        require(2 not in by_job and 9 in by_job, "full hit or cancelled prompt missing")
        by_job[2] = by_job[1]
    for row in lines:
        if row.startswith("G01_HTTP id "):
            job, token = map(int, row.split()[2:])
            require(token >= 0, "invalid output")
            emitted[job].append(token)
    expected = set(range(1, 12)) if width == 1 else set(range(1, 13)) - {9}
    require(set(emitted) == expected and {k: len(v) for k, v in emitted.items()} == advances,
            "decode accounting")
    pairs = defaultdict(list)
    for job, tokens in emitted.items():
        key = digest(json.dumps(by_job[job]).encode())
        pairs[key].append(digest(json.dumps(tokens).encode()))
    require(by_job[1] == by_job[2] and len(pairs) == 10 and all(len(set(vals)) == 1 for vals in pairs.values()),
            "distinct prompts or full restore mismatch")
    return pairs


def compare(plan, files):
    counts = plan["counts"]
    require(json.loads(files["tokens.json"]) == fixture(), "request fixture")
    rows = files["c8.server.log"].splitlines()
    result = json.loads(files["c8.result.json"])
    summary = replies(result, counts, "ar")
    witness = schedule(rows, result, counts)
    calls(rows)
    single = streams(files["c1.server.log"].splitlines(), 1)
    multi = streams(rows, 8)
    require(single.keys() == multi.keys(), "different physical prompts")
    state = json.loads(files["c8.final.json"])["scheduler"]
    require(state["completed"] == 11 and state["cancelled"] == 1
            and state["executor"]["cancel_during_prefill"] == 1
            and all(state[k] == 0 for k in ("active", "queued", "output_blocked",
                                           "failed", "output_validation_errors")), "drain")
    trace = list(events(rows))
    begins = [n for n, _, kind, _, _ in trace if kind == 3]
    ends = [n for n, _, kind, _, _ in trace if kind == 4]
    executor = state["executor"]
    require(executor["decode_started"] == executor["decode_returned"] == len(begins) == len(ends)
            and executor["prefill_started"] == executor["prefill_returned"]
            == sum(len(turn["chunks"]) for turn in witness["turns"]), "executor counters")
    releases = {job: stamp[0] for job, stamp in witness["releases"]}
    intervals = [(serial, releases[job]) for job, serial in witness["grants"]]
    require(all(start < end for start, end in intervals), "backwards cold turn")
    overlaps = sum(start <= serial <= end for start, end in intervals for serial in begins)
    require(not overlaps and all(a < b for a, b in zip(begins, ends, strict=True))
            and not any(a <= end and b >= start for start, end in intervals
                        for a, b in zip(begins, ends, strict=True)), "overlapping decode")
    require(witness["resume"] == min(n for n in begins if n > releases[9]), "missed resumption")
    widths = Counter(len(batch) for _, _, kind, _, batch in trace if kind == 3)
    require(widths[1] == executor["decode_single_calls"]
            and sum(widths.values())-widths[1] == executor["decode_batches"]
            and sum(n*k for n, k in widths.items() if n > 1) == executor["decode_batch_rows"],
            "single / batched dispatch")
    require(state["generated_tokens"] == sum(x["generated"] for x in summary.values()), "token total")
    control = json.loads(files["c1.result.json"])
    require(control.keys() == summary.keys(), "control request identities")
    for key, entry in control.items():
        text = "".join(c["delta"].get("content") or "" for _, frame in entry["frames"]
                       for c in frame.get("choices", []))
        timing, = [frame["lie_timings"] for _, frame in entry["frames"] if "lie_timings" in frame]
        require(entry["status"] == 200 and digest(text.encode()) == summary[key]["output"]
                and timing["decode_tokens"] == summary[key]["generated"]
                and timing["prefill_tokens"] == counts[key] and not timing["cached_tokens"],
                "response mismatch "+key)
    for mode, width in (("c1", 1), ("c8", 8)):
        args = json.loads(files[mode+".argv.json"])
        final = json.loads(files[mode+".final.json"])
        require(final["backend"]["build_id"] == plan["commit"] and not final["backend"]["mtp"]
                and final["cache"]["hits"] == (2 if width == 8 else 0)
                and final["scheduler"]["max_active"] == width
                and final["scheduler"]["policy"] == "cold-exclusive"
                and json.loads(files[mode+".server-exit.json"]) == {"exit": 0}
                and args[args.index("--kv-cache-ram-mb")+1] == ("0" if width == 1 else "auto"),
                "server configuration or shutdown")
    return dict(records=witness["records"], max_active=witness["peak"],
                cold_owners=[k for k, _ in witness["grants"]], new_decode_during_cold=overlaps,
                decode_dispatches=len(begins), batches_by_width=dict(sorted(widths.items())),
                multirow_batches=executor["decode_batches"], prefill_calls=executor["prefill_started"],
                cancelled_job=9, cancel_to_retire_ms=(witness["cancelled"][1]-witness["disconnect"])/1e6,
                resumed_decode_serial=witness["resume"], batches_of_eight=witness["wide"],
                batches_between_suffix_chunks=len(witness["suffix_batches"]), ninth_status=429,
                identical_selected_ids=sum(len(ids) for key, ids in multi.items() if ids == single[key]),
                c1=single, c8=multi, replies=summary, generated_tokens=state["generated_tokens"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    args = parser.parse_args()
    plan, files, info = release(args.scope)
    if "binaries_sha256" in info:
        info["server_sha256"] = info.pop("binaries_sha256")["synapse-lie-server"]
    info["build_exit"] = json.loads(files["masked-build-exit.json"])["exit"]
    if info["exit"] == 0:
        outcome = compare(plan, files)
        require(outcome["identical_selected_ids"] == 11
                and json.loads(files["review.json"])["matched_protocol"], "parity")
        info["diagnostic"] = outcome
    print(json.dumps(info, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
