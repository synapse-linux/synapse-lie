#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Disjoint kernel duration ledger for the historical Q2 C8 prefill trace."""
from collections import Counter
import json
from pathlib import Path
from statistics import median
import sys

from c8_dispatch import launches
import c8_hc_gdn as history
from c1_attention import release
from report import check, sha


def chunk(rows):
    # There can be unrelated initialization or decode after the vocabulary
    # projection and before the next embedding. Do not price it as prefill.
    ends = [i for i, row in enumerate(rows)
            if row[1] == "mul_mat_vec_q8" and row[2] == 7946240]
    check(len(ends) == 1, "missing or ambiguous vocabulary projection")
    body = rows[:ends[0]+1]
    check(body[0][1:3] == ("EmbedKernel", 2048*256), "wrong input")
    counts = Counter(row[1] for row in body)
    sparse = counts["SelectMarkKernel"] == 48
    check(counts["SelectScoreKernel"] == counts["SelectMarkKernel"] == 48*int(sparse)
          and counts["AttentionKernel"] == 12 and counts["RoutedQ2HalfStorageKernel"] == 48,
          "incomplete attention or MoE chain")
    ns = Counter()
    for i, row in enumerate(body):
        check(row[3] > 0, "invalid duration")
        if row[1] == "AttentionKernel":
            check(row[2] == 6144 and body[i-1][1] == ("SelectMarkKernel" if sparse else "PoolBlocksKernel")
                  and body[i+1][1] == "SigmoidMulKernel", "unexpected attention dispatch")
        ns[row[1]] += row[3]
    return dict(sparse=sparse, calls=len(body), attention_ns=ns["AttentionKernel"],
                kernel_ns=sum(ns.values()))


def analyze(rows):
    check(all(r[0] == i for i, r in enumerate(rows, 1)), "discontinuous dispatch IDs")
    starts = [i for i, row in enumerate(rows) if row[1] == "EmbedKernel"] + [len(rows)]
    chunks = [chunk(rows[i:j]) for i, j in zip(starts, starts[1:]) if rows[i][2] == 2048*256]
    check([c["sparse"] for c in chunks] == [False]*8 + [True]*24, "unexpected historical chunk order")
    ledger = {}
    for key, group in (("dense", chunks[:8]), ("sparse", chunks[8:]), ("total", chunks)):
        attention = sum(c["attention_ns"] for c in group)
        kernels = sum(c["kernel_ns"] for c in group)
        ledger[key] = dict(chunks=len(group), attention_ns=attention, kernel_ns=kernels,
                           median_ms=median(c["attention_ns"] for c in group)/1e6,
                           kernel_share_pct=100*attention/kernels)
    return dict(chunks=chunks, ledger=ledger)


def report(evidence):
    root = evidence/history.RUN
    plan, review, record = release(root, history.PLAN)
    path = root/"remote"/(history.NAMES[0]+"_kernel_trace.csv")
    check(review["exact"] and review["witness_verified"] and sha(path) == review["profile"]["sha256"],
          "wrong Q2 trace")
    rows = launches(path)
    check(len(rows) == review["profile"]["total"], "missing dispatches")
    return dict(build=plan["assets"]["bench"]["identity"]["build_id"],
                window=record, trace_sha256=sha(path), diagnostic_only=True, **analyze(rows))


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, sort_keys=True))
