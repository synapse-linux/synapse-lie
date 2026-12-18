#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile committed target chains with the reached vector pass widths."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re

from analyze import check
from report import read, report


FIXED = "3230517238471c94c0bc5705e45246b63235384204e6a6ffa5a768a882971ee5"
FILTERED = "3c680bfd86a870bc5d23db6d2ff3ecb1cb32eefa11d27c1e9f1b276ebd14e1c6"


def pass_widths(lines):
    """Count partitions for operators sliced at eight, excluding scalar calls."""
    sizes = Counter()
    scalar = scalar_rows = full = wide = group = positions = 0
    expected = None
    for line in lines:
        if line.startswith("G01_DRAFT "):
            check(expected is None, "missing vector pass witness")
            fields = list(map(int, line.split()[1:]))
            gid, n, index, offset = fields[:4]
            if not index:
                group += 1
                positions = 0
            check(gid == group and offset == positions, "invalid target chain")
            positions += fields[6]
            if n == 1:
                scalar += 1
                scalar_rows += positions
            elif index + 1 == n:
                expected = n, positions
        elif line.startswith("LIE_QWEN_MTP_BATCH_WITNESS "):
            match = re.fullmatch(r"LIE_QWEN_MTP_BATCH_WITNESS sessions=(\d+) target_rows=(\d+)", line)
            check(match and tuple(map(int, match.groups())) == expected, "wrong pass witness")
            n, rows = expected
            check(2 <= n <= 8 and n <= rows <= 2*n, "invalid vector width")
            sizes[str(rows)] += 1
            full += n == 8
            wide += rows > 8
            expected = None
    check(expected is None and full > 0, "missing final witness or full group")
    vector = sum(sizes.values())
    return dict(vector_passes=vector, vector_positions=sum(int(k)*v for k, v in sizes.items()),
                vector_passes_over_eight=wide, partitions_at_eight=vector+wide,
                full_groups=full, vector_passes_by_width=dict(sizes),
                scalar_passes=scalar, scalar_positions=scalar_rows)


def compare(fixed, filtered):
    trials = {}
    source = None
    for name, scope, digest in (("fixed", fixed, FIXED), ("filtered", filtered, FILTERED)):
        audit = report(scope, digest, name == "filtered")
        root = scope / "remote"
        plan = read(root / "plan.json")
        identity = (plan["references"], plan["model_assets"], plan["benchmark"],
                    plan["build_proof"]["trace_sha256"], plan["build_proof"]["source_sha256"])
        if source is None:
            source = identity
        check(source == identity, "different inputs, references or observer")
        for model, result in audit["trials"].items():
            lines = (root / (model + "-mtp-a.stderr")).read_text().splitlines()
            counts = pass_widths(lines)
            seeds = result["seed_sizes"]
            check(counts["vector_positions"] + counts["scalar_positions"] == result["target_positions"]
                  and counts["scalar_passes"] + counts["vector_passes"] ==
                  result["calls"] + sum(seeds) - len(seeds), "target ledger mismatch")
            trials.setdefault(model, {})[name] = counts
    return dict(score_plan_sha256=FIXED, filter_plan_sha256=FILTERED, trials=trials,
                diagnostic_only=True, partition_unit="logical groups of at most eight vector rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("fixed", type=Path)
    parser.add_argument("filtered", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.fixed, args.filtered), indent=2, sort_keys=True))
