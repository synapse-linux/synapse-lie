#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile the archived Halo owner traces with the six-plus-two CPU controls."""
import json
from math import ceil
from pathlib import Path
from statistics import median

from report import check, read, sha

ARCHIVE = Path("g01-scheduler-reference-audit-20261216-r1") / "receipts"
STAGGERED = "g01-halo-serving-staggered-20261210-r2"
CACHE = "g01-halo-serving-cache-q4-20261210-r1"
METRICS = "g01-halo-serving-metrics-20261210-r1"
# Plan, strong closure, release and independent review, in that order.
DIGESTS = {
    STAGGERED: (
        "36a4b38ffd748d2ab94ebbf51e88867640440a26db5bb843b674c9362b6cb580",
        "7788d1205829942a37908282cdc5c7a7b56757ec5a32fbbebc4e40b7a8905834",
        "f1a711dedb5cdd5dd706c72e255e116e2622e52fd94636c66778f0047ab7e05b",
        "4ff4ad52aa866e025edf37559b9ddcb34395308c05cebbf12beeff27b0df4c21"),
    CACHE: (
        "c7a555a8900fcf32833a7dc7c79f5def10fd923ce3637e1efb96f7a241868f49",
        "2bfc93d0d30429e297522b41b39f5fe316565ca5bed7ff12db97c554f8f7b3c0",
        "8cff4a9ff8e60aa59a438fa575995e1ba886eb675ccaf48975de00288a5ab0e0",
        "fcd54e8aa34186df90cb4c4fb49d690f4b9872e481b17b38b6779a9fc4a4d377"),
    METRICS: (
        "d7000e7b111db043429b914f0d3d70405d4518cc36b1428fae28e475258fa636",
        "4d698be8f43420c93484617c85fb35433b84ba94efd6afed4ea24b5e456e241b",
        "ccbd185a8d4ab0776d4ce63e8c87685d5bfb2c8f2c75ea409fd6b3c51b8a77eb",
        "89db393590d594ce796cad4d8fcb87d14c8c39695b28c3b8d4d67d205bfcc11f"),
}
POLICIES = ("fair", "sweep", "cold-exclusive")
PEERS = set(range(1, 7))


def tails(values, *, rank_p50=False):
    order = sorted(values)
    check(order and order[0] >= 0, "missing or negative sample")
    p50 = order[(len(order)-1)//2] if rank_p50 else median(order)
    return dict(count=len(order), p50=p50, p95=order[ceil(.95*len(order))-1],
                p99=order[ceil(.99*len(order))-1], max=order[-1])


def peer_intervals(events):
    """Include the interval crossing A's admission. Tokens in one MTP return share a timestamp."""
    counts = dict.fromkeys(range(1, 9), 0)
    last, gaps, nonempty = {}, [], []
    arrived = False
    for event in events:
        if event["kind"] == "admitted" and event["rows"][0][0] == 7:
            check(set(last) == PEERS, "A did not arrive during decode")
            arrived = True
        if event["kind"] != "decode_end":
            continue
        for job, _, tokens, _ in event["rows"]:
            check(tokens >= 0, "negative decode count")
            counts[job] += tokens
            if not tokens or job not in PEERS:
                continue
            if arrived:
                interval = (event["ns"] - last[job])/1e6
                nonempty.append(interval)
                gaps.extend([interval] + [0.0]*(tokens-1))
            last[job] = event["ns"]
    check(list(counts.values()) == [96]*6 + [48]*2, "wrong executor return counts")
    # Archived owner percentiles use nearest rank even for the 50th percentile.
    return dict(peer_itl_ms=tails(gaps, rank_p50=True), peer_nonempty_ms=tails(nonempty, rank_p50=True))


def reference(folder):
    """Only original executables stay on the GPU host. Require their sealed identities."""
    label = folder.name
    review = "serving-metrics-review.json" if label == METRICS else "serving-review.json"
    files = ("plan.json", "strong-closure.json", "release.json", review)
    expected = DIGESTS[label]
    check(tuple(sha(folder/f) for f in files) == expected, "reference digest")
    plan, strong, receipt, graded = [read(folder/f) for f in files]
    check(strong["plan_sha256"] == receipt["plan_sha256"] == expected[0] and
          receipt["strong_closure_sha256"] == expected[1] and not strong["failure"] and
          strong["registry_owned"] and strong["model_metadata_unchanged"] and strong["retirement_passed"]
          and not receipt["future_grant"], "historical closure")
    hashes = strong["artifact_hashes"]
    binary = plan["assets"]["server" if label == METRICS else "trace"]
    program = Path(binary["path"]).name
    check(hashes[program] == binary["sha256"], "reference executable drift")
    for filename, digest in hashes.items():
        path = folder / filename
        if filename != program:
            check(path.resolve().is_relative_to(folder.resolve()) and sha(path) == digest, filename)
    return plan, graded, len(hashes)


def events_for(folder, name, policy):
    *events, footer = map(json.loads, (folder/f"{name}.trace.jsonl").read_text().splitlines())
    check(footer == dict(finished=True, mode=POLICIES.index(policy), records=len(events),
                         dropped=0, pending=0, exact=1), "incomplete owner trace")
    last = 0
    for i, event in enumerate(events, 1):
        check(event["serial"] == i and event["clock_valid"] and event["ns"] >= last and
              event["status"] == 0, "event order or status")
        last = event["ns"]
    return events


def staggered(events, policy):
    """Count dispatch starts only. A seven-row batch between exclusive prompts is legal."""
    exclusive = policy == "cold-exclusive"
    owner = dispatch = None
    ids, retired, acquired, released = [], [], [], []
    positions = {7: 0, 8: 0}
    steps, inside, between = [], [], []
    peak = 0
    before, after = set(), set()
    for event in events:
        kind, rows = event["kind"], event["rows"]
        jobs = tuple(r[0] for r in rows)
        job = jobs[0]
        if kind == "admitted":
            ids.append(job)
        elif kind == "retired":
            retired.append(job)
        elif kind == "cold_acquired":
            check(exclusive and owner is None and dispatch is None, "overlapping owner")
            acquired.append(job)
            owner = job
        elif kind == "cold_released":
            check(owner == job and dispatch is None and
                  (job in PEERS or positions[job] == 1916), "early release")
            released.append(job)
            owner = None
        elif kind in ("prefill_begin", "decode_begin"):
            check(dispatch is None and len(set(jobs)) == len(jobs), "concurrent or duplicate dispatch")
            dispatch = (kind.replace("_begin", "_end"), jobs)
            if kind == "prefill_begin":
                check(len(jobs) == 1 and (not exclusive or owner == job), "non-owner prompt")
                continue
            check(owner is None, "decode inside exclusive prefill")
            peak = max(peak, len(jobs))
            if not steps:
                before.update(jobs)
            elif any(0 < n < 1916 for n in positions.values()):
                inside.append(len(jobs))
            elif positions[8] == 0:
                between.append(sorted(jobs))
            elif positions[8] == 1916:
                after.update(jobs)
        elif kind in ("prefill_end", "decode_end"):
            check(dispatch == (kind, jobs), "unpaired dispatch")
            dispatch = None
            if kind == "prefill_end" and job in positions:
                n = min(512, 1916 - positions[job])
                positions[job] += n
                check(n > 0 and rows[0][1:3] == [positions[job], n], "wrong cold frontier")
                steps.append(job)
        else:
            check(kind in ("output_blocked", "output_resumed"), "unexpected cache or scheduling event")
    check(ids == list(range(1, 9)) and sorted(retired) == ids and before == PEERS and
          after == set(ids) and peak == 8 and owner is None and dispatch is None, "missing rows or retirement")
    check(acquired == released == (ids if exclusive else []) and
          between == ([ids[:7]] if exclusive else []), "owner order or missing seven-row resume")
    check(steps == ([7]*4 + [8]*4 if exclusive else [7, 8]*4)
          and len(inside) == (7, 3, 0)[POLICIES.index(policy)], "different mixed arrival")
    return dict(records=len(events), peak=peak, inside=inside, between=between,
                chunks="".join("A" if job == 7 else "B" for job in steps))


def reuse(events):
    owners, released, cached, computed = [], [], {}, {1: [], 2: [], 3: [], 4: []}
    owner = pending = None
    frontiers = dict.fromkeys(computed, 0)
    for event in events:
        kind = event["kind"]
        job, at, tokens, _ = event["rows"][0]
        if kind == "cold_acquired":
            check(owner is None and not frontiers[job], "invalid cold owner")
            owners.append(job)
            owner = job
        elif kind == "cold_released":
            check(owner == job and pending is None and at == frontiers[job] == 1917, "early release")
            released.append(job)
            owner = None
        elif kind == "prefill_reused":
            check(owner is None and not frontiers[job] and at == tokens, "late or duplicate reuse")
            cached[job] = tokens
            frontiers[job] = at
        elif kind == "prefill_begin":
            check(owner == (None if job in cached else job) and pending is None and
                  at == frontiers[job], "bad suffix dispatch")
            pending = (job, at + tokens, tokens)
        elif kind == "prefill_end":
            check(pending == (job, at, tokens), "unpaired prefill")
            computed[job].append(tokens)
            frontiers[job] = at
            pending = None
        elif kind == "decode_begin":
            check(owner is None and pending is None, "early cache decode")
    check(owner is None and pending is None and owners == released == [1, 4] and cached == {2: 1917, 3: 1853}
          and computed[2] == [] and computed[3] == [13, 64] and
          computed[1] == computed[4] == [512, 512, 512, 317, 64], "invalid cache exemption")
    return dict(owners=owners, restored=cached, computed=computed, records=len(events))


def trace_report(evidence):
    result = {}
    for label in (STAGGERED, CACHE):
        folder = evidence/ARCHIVE/label
        plan, review, hashes = reference(folder)
        cases = {}
        for name, sealed in review.items():
            events = events_for(folder, name, sealed["policy"])
            check(sealed["events"] == len(events) and not sealed["lost"], "review disagreement")
            if name.startswith("cache-"):
                cases[name] = reuse(events)
            else:
                trial = read(folder/f"{name}.result.json")
                check(trial["overflow"]["status"] == 429 and
                      trial["overflow"]["body"]["error"]["code"] == "queue_full", "ninth request")
                cases[name] = dict(**staggered(events, sealed["policy"]), **peer_intervals(events))
        result[label] = dict(digests=DIGESTS[label], hashes=hashes, cases=cases,
                             source=plan["assets"]["trace"]["identity"]["build_id"])
    return result


if __name__ == "__main__":
    import sys
    print(json.dumps(trace_report(Path(sys.argv[1])), indent=2, sort_keys=True))
