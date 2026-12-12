#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Audit wall time of synchronized full-cohort target calls, never benchmark TG."""
import argparse
from collections import defaultdict
from itertools import groupby
import json
from pathlib import Path
from statistics import median

from analyze import check
from compare import compare, pass_widths
from report import read, sha, verification


def target_windows(lines):
    """The host observer repeats the same start/end pair for each user's commit."""
    counts = pass_widths(lines)
    rows = (list(map(int, line.split()[1:])) for line in lines if line.startswith("G01_DRAFT "))
    windows = []
    previous_end = 0
    for gid, group in groupby(rows, lambda r: r[0]):
        peers = list(group)
        n = len(peers)
        check(1 <= n <= 8 and all(len(r) == 23 and r[1:3] == [n, j]
                                 for j, r in enumerate(peers)), "invalid cohort rows")
        check(len({r[4] for r in peers}) == n, "duplicate slot")
        start, end = peers[0][-3:-1]
        check((n == 1 and start == end == 0) or (n > 1 and previous_end < start < end),
              "invalid target window")
        last = end if n > 1 else previous_end
        for row in peers:
            check(row[-3:-1] == [start, end] and last <= row[-1], "inconsistent target clocks")
            check(row[15:20] == [0, 0, 0, 1, 0] and 1 <= row[7] <= row[6] <= 2,
                  "non-greedy or failed commit")
            last = row[-1]
        previous_end = last
        if n == 8:
            width = sum(r[6] for r in peers)
            windows.append(dict(group=gid, positions=width, accepted=sum(r[7]-1 for r in peers),
                                target_ns=end-start, finish_ns=last-end))
    check(len(windows) == counts["full_groups"], "full cohort mismatch")
    return windows


def summarize(windows):
    bins = defaultdict(list)
    for w in windows:
        bins[w["positions"]].append(w)
    result = {}
    for width, runs in sorted(bins.items()):
        durations = [w["target_ns"] for w in runs]
        mid = median(durations)
        result[str(width)] = dict(
            calls=len(runs), median_ns=mid, min_ns=min(durations), max_ns=max(durations),
            median_absolute_deviation_ns=median(abs(ns-mid) for ns in durations),
            accepted=sum(w["accepted"] for w in runs), proposed=(width-8)*len(runs))
    return result


def audit(base):
    scopes = {k: base / f"g01-unified-{stem}-trace-c8-20261212-r1" for k, stem in (
        ("adaptive", "mtp-price"), ("kv", "vector-kv"),
        ("fixed", "confidence"), ("filtered", "filter"))}
    # Reuse the sealed model reviews, including all per-user token checks.
    verification["vector_report"](scopes["kv"], True, scopes["adaptive"])
    compared = compare(scopes["fixed"], scopes["filtered"])
    sources = {}
    models = {"q2": {}, "q4": {}}
    expected = None
    for key, scope in scopes.items():
        root = scope / "remote"
        plan = read(root / "plan.json")
        identity = (plan["references"], plan["tokens_sha256"], plan["model_assets"],
                    plan["build_proof"]["trace_sha256"], plan["build_proof"]["source_sha256"])
        if expected is None:
            expected = identity
        check(identity == expected, "different inputs, references or host observer")
        sources[key] = dict(scope=scope.name, plan_sha256=sha(root / "plan.json"),
                            binary_sha256=plan["assets"]["candidate"]["sha256"])
        for model, modes in models.items():
            log = root / f"{model}-mtp-a.stderr"
            lines = log.read_text().splitlines()
            windows = target_windows(lines)
            if key in ("fixed", "filtered"):
                check(len(windows) == compared["trials"][model][key]["full_groups"], "trace drift")
            modes[key] = dict(full_calls=len(windows), widths=summarize(windows), log_sha256=sha(log))
    return dict(diagnostic_only=True, sources=sources, trials=models, trace_sha256=expected[3],
                tokens_sha256=expected[1], users=8, phase="forward plan return to completion entry")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(audit(parser.parse_args().evidence), indent=2, sort_keys=True))
