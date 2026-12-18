#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Warm synthetic BF16 file, opposite orders, measured sampling cost and negative traces."""
import json
from pathlib import Path
import subprocess
import sys
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from row_clock.spans import clocks, require
from row_pages.reads import observations


def run(binary):
    result = subprocess.run([binary], capture_output=True, text=True)
    if result.returncode:
        print(result.stderr[-2000:], file=sys.stderr)
        sys.exit(result.returncode)
    lines = result.stderr.splitlines()
    tickets = clocks(lines)
    require(len(tickets) == 129 and all(t["calls"] == 16 for t in tickets[1:]), "fixture")
    return lines, sum(t["ready_ns"] - t["submitted_ns"] for t in tickets[1:])


def reject(lines):
    try:
        observations(lines)
    except ValueError:
        return
    raise AssertionError("corrupt trace was accepted")


def check(lines):
    data = observations(lines)
    require(data["view"][2:] == [0, 32055*320], "fixture range")
    splits, unsplit = [], []
    for k, ticket in enumerate(data["decode"]):
        for i, row in enumerate(ticket["reads"]):
            require(row["row"] == (k-i) % 32055, "worker/job mismatch")
            first = row["offset"]//4096
            last = (row["offset"]+319)//4096
            require(row["full"] == 1+2*(last-first), "coverage")
            (splits if last != first else unsplit).append(row)
    require(splits and unsplit and len(splits)+len(unsplit) == 2048, "straddles")
    require(any(r["before"] == 3 for r in splits), "missing second resident page")
    return dict(submission_ns=sum(t["sample_ns"] for t in data["decode"]),
                worker_sample_ns=median(r["sample_ns"] for r in splits+unsplit), split=len(splits))


def negatives(lines):
    idx = next(i for i, s in enumerate(lines) if s.startswith("G01_READ "))
    values = json.loads(lines[idx].split(" ", 1)[1])
    require(values[:3] == [2, 0, 0], "first job")
    reject(lines[:idx]+lines[idx+1:])
    reject(lines+[lines[idx]])
    for index, value in [(0, 1), (1, 4), (2, 1), (3, 3), (4, 2), (5, 2),
                         (6, 0), (7, 0), (8, values[8]+1), (9, 0), (10, -1)]:
        bad = values.copy()
        bad[index] = value
        reject(lines[:idx]+["G01_READ "+json.dumps(bad)]+lines[idx+1:])
    reject([s for s in lines if not s.startswith("G01_VIEW_TIME ")])


if __name__ == "__main__":
    for arm in (1, 2, 2, 1):
        trace, total = run(sys.argv[arm])
        extra = {}
        if arm == 2:
            extra = check(trace)
            negatives(trace)
        else:
            require(not any(s.startswith("G01_READ ") for s in trace), "control observed pages")
        print(json.dumps(dict(arm=arm, total_ns=total, **extra)))
