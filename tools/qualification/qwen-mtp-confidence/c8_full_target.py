#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Attribute the historical HC/GDN trace to full C8 target work only."""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path

from c1_attention import release
import c8_decode_work as stages
import c8_dispatch as dispatch
import c8_hc_gdn as hc
from report import check, sha

TRACE = "992e3a1d405b7d3b2cb2610e92f2dc3eeb191588fc3346721a9a1217552cd471"
FAMILIES = {**stages.GROUP, hc.PACKED: "HC up", "HcPairDownKernel": "HC down"}
EXPECTED = {"Q2DownRowsKernel": 96, "Iq2CrossSliceGate": 48,
            "HcPairDownKernel": 194, hc.PACKED: 97, "GdnKernel": 36,
            "AttentionKernel": 96, "RouterTopKKernel": 96,
            "mul_mat_vec_q8": 496, "mul_mat_q8_decode_batch": 49}


def groups(block):
    """Keep inclusive costs separate from the union of timestamp intervals."""
    check(len({row[5] for row in block}) == 1, "multiple streams")
    end = previous = block[0][4]
    union = 0
    families = defaultdict(list)
    for _, name, _, ns, start, _ in block:
        check(ns > 0 and start >= previous, "out of order or invalid duration")
        check(name in FAMILIES, "unknown kernel "+name)
        families[FAMILIES[name]].append(ns)
        union += max(0, start+ns-max(start, end))
        previous, end = start, max(end, start+ns)
    return families, end-block[0][4], union


def blocks(rows):
    starts = [i for i, row in enumerate(rows) if row[1] == "EmbedKernel"] + [len(rows)]
    for i, j in zip(starts, starts[1:]):
        if rows[i][2] != 16*256:
            continue
        block = rows[i:j]
        counts = Counter(row[1] for row in block)
        if counts[stages.DRAFT] or counts["MtpHiddenVec4Kernel"]:
            check(stages.segment(block)["kind"] == "draft", "ambiguous draft")
            continue
        check(all(counts[name] == n for name, n in EXPECTED.items()), "incomplete target")
        hc.projections(block, 16, {})
        yield block


def summary(values):
    samples = sorted(values)
    return dict(count=len(values), ns=sum(values), mean_ns=sum(values)/len(values),
                p95_ns=samples[(95*len(values)-1)//100])


def attribution(selected):
    durations, costs = defaultdict(list), defaultdict(list)
    spans = []
    covered = 0
    for block in selected:
        components, span, union = groups(block)
        covered += union
        for family, samples in components.items():
            durations[family].extend(samples)
            costs[family].append(sum(samples))
        spans.append(span)
    check(len(spans) == 76, "full target count")
    total = sum(sum(samples) for samples in durations.values())
    result = {}
    for family, samples in durations.items():
        by_call = summary(costs[family] + [0]*(len(spans)-len(costs[family])))
        result[family] = dict(dispatch=summary(samples), per_call=by_call,
                              kernel_pct=100*by_call["ns"]/total)
    return dict(calls=len(spans), positions=16*len(spans), families=result,
                kernel_ns=total, spans=summary(spans), covered_ns=covered,
                gap_ns=sum(spans)-covered, overlap_ns=total-covered)


def hc_pairs(selected):
    """Distinguish two adjacent eight-row launches from one two-tile dispatch."""
    first, second, gaps = [], [], []
    for block in selected:
        locations = [i for i, row in enumerate(block) if row[1] == "HcPairDownKernel"]
        check(len(locations) == 194, "wrong HC down count")
        for i, j in zip(locations[::2], locations[1::2], strict=True):
            left, right = block[i], block[j]
            check(j == i+1 and left[2] == right[2] == 320*512 and left[5] == right[5],
                  "unmatched HC down pair")
            first.append(left[3])
            second.append(right[3])
            gaps.append(right[4]-left[4]-left[3])
    return dict(first=summary(first), second=summary(second),
                positive_gap_ns=sum(max(g, 0) for g in gaps),
                overlap_ns=sum(max(-g, 0) for g in gaps))


def report(evidence):
    scope = evidence/hc.RUN
    plan, review, record = release(scope, hc.PLAN)
    path = scope/"remote"/(hc.NAMES[0]+"_kernel_trace.csv")
    check(sha(path) == review["profile"]["sha256"] == TRACE and review["full_pairs"] == 76
          and review["exact"] and review["exact_drafts"] and review["witness_verified"],
          "wrong HC witness")
    rows = dispatch.launches(path)
    check(len(rows) == review["profile"]["total"] == 416424 and
          all(r[0] == i for i, r in enumerate(rows, 1)), "incomplete dispatch sequence")
    selected = list(blocks(rows))
    return dict(diagnostic_only=True, scope=hc.RUN, window=record, trace_sha256=TRACE,
                build=plan["assets"]["bench"]["identity"]["build_id"],
                tokens_sha256=plan["tokens_sha256"], hc_down=hc_pairs(selected),
                **attribution(selected))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    print(json.dumps(report(cli.parse_args().evidence), sort_keys=True, indent=2))
