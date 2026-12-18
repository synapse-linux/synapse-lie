#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay private Spark HTTP receipts. No server, network or GPU required."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime, timezone
from hashlib import sha256
import json
from pathlib import Path

from c8_http_turns import fixture
from c8_http_turns_result import calls
from c8_http_turns_review import events, replies, require, schedule


def digest(raw):
    return sha256(raw).hexdigest()


def release(root):
    raw = (root / "plan.json").read_bytes()
    plan = json.loads(raw)
    record = json.loads((root / "post-release.log").read_bytes())
    files = record["files"]
    hashes = {key: digest(value.encode()) for key, value in files.items()}
    rc = int((root / "submit.exit").read_text())
    require(root.name == plan["label"] and digest(raw) == record["plan_sha256"]
            == (root / "plan.sha256").read_text().strip() and files["plan.json"].encode() == raw
            and record["passed"] and record["file_sha256"] == hashes, "receipt mismatch")
    result = json.loads(files["result.json"])
    obs = [json.loads(row) for row in files["observations.jsonl"].splitlines()]
    require(rc == record["exit"] == result["exit_code"] == result["child_exit_code"]
            and result["child_absent"] and not result["remaining_owned_identities"]
            and [result["lease"][key] for key in ("device", "inode")] == plan["original_lock"]
            and record["scans"] == [dict(gpu_clients=[], active_owned=[])] * 2
            and obs and all(not row["violations"] and row["gpu_uuid"] == plan["gpu"] for row in obs)
            and json.loads(files["retirement.json"]) == dict(private_build_removed=True,
                                                              container_absent=True), "release")
    info = dict(scope=root.name, plan_sha256=digest(raw), commit=plan["commit"], exit=rc,
                registry_sha256=record["registry_sha256"], artifacts=len(files), release_scans=2,
                ended_utc=datetime.fromtimestamp(result["ended_ns"]/1e9, timezone.utc).isoformat(),
                peak_sampled_gpu_c=max(row["gpu_c"] for row in obs),
                elapsed_s=result["elapsed_s"], source_sha256=plan["source_sha256"])
    if "strong-collection.json" in files:
        strong = json.loads(files["strong-collection.json"])
        require(strong["runtime_gates_passed"] and not strong["future_grant"]
                and strong["plan_sha256"] == digest(raw)
                and all(hashes[key] == expected for key, expected in strong["artifact_hashes"].items())
                and strong["binary_sha256"] == dict(line.split()[::-1]
                                                     for line in files["binary-list.txt"].splitlines()),
                "collection")
        info.update(collection_sha256=hashes["strong-collection.json"],
                    server_sha256=strong["binary_sha256"]["synapse-lie-server"])
    else:
        require(rc != 0, "missing collection on success")
    return plan, files, info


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
    info["build_exit"] = json.loads(files["masked-build-exit.json"])["exit"]
    if info["exit"] == 0:
        outcome = compare(plan, files)
        require(outcome["identical_selected_ids"] == 11
                and json.loads(files["review.json"])["matched_protocol"], "parity")
        info["diagnostic"] = outcome
    print(json.dumps(info, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
