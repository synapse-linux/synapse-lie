#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the matched original Q2 AR walk to 64K and report depth bands."""
import argparse
import json
from pathlib import Path
import runpy
from statistics import median

from c1_attention import release
from c1_integrated_walk import CAMPAIGNS, rates, seconds
from c1_q4_order import compare, page_report
from report import check, sha


NAME = "g01-q2-original-ar-order64k-20261218-r1"
PLAN = "9eee9848e6841cda7dfbfcdd5c0810f60f86af93d05c27e6fa8321ed83de88d4"
FRONTIERS = tuple(range(2048, 65537, 2048))
BANDS = ((2048, 8192), (10240, 32768), (34816, 65536))


def depth_bands(trials, bands=BANDS):
    """Report each adjacent pair without pooling endpoints as repeated trials."""
    summaries = []
    for low, high in bands:
        pairs = []
        for left, right in zip(trials[::2], trials[1::2], strict=True):
            ordered = sorted((left, right), key=lambda r: r["arm"])
            ra, rb = [[p for p in s["rows"] if low <= p["frontier"] <= high] for s in ordered]
            a, b = rates(ra), rates(rb)
            pairs.append(dict(
                order=left["arm"]+right["arm"],
                reference=a, integrated=b,
                extra_pp_s=seconds(rb, "pp_ns")-seconds(ra, "pp_ns"),
                delta_pct={k: 100*(b[k]/a[k]-1) for k in ("pp", "tg")}))
        summaries.append(dict(
            start=low, end=high, pair_samples=pairs,
            median_reference={k: median(p["reference"][k] for p in pairs) for k in ("pp", "tg")},
            median_integrated={k: median(p["integrated"][k] for p in pairs) for k in ("pp", "tg")}))
    return summaries


def report(evidence):
    scope = evidence / NAME
    earlier = evidence / "g01-unified-halo-walk8k-20261212-r1"
    recent = evidence / CAMPAIGNS["q2"][0]
    predecessor = page_report(evidence)["window"]
    plan, review, record = release(
        scope, PLAN, predecessor,
        retained_assets={"a": earlier/"bench-candidate", "b": recent/"bench"})
    check(sha(scope/"review.py") == plan["review_sha256"], "local replay changed")
    replay = runpy.run_path(str(scope/"review.py"))["review"](scope/"remote", PLAN)
    check(replay == review, "independent replay differs")
    recent_plan, _, _ = release(recent, CAMPAIGNS["q2"][1])
    check(plan["tokens_sha256"] == recent_plan["tokens_sha256"] and
          plan["expected"] == recent_plan["expected"]["q2-ar"][:len(FRONTIERS)], "prior Q2 witness drift")
    names = [entry["name"] for entry in plan["work"][2:]]
    check(len(names) == 4 and set(names) == set(review["cases"]), "trial set mismatch")
    trials = [review["cases"][name] for name in names]
    return dict(
        window=record, corpus_sha256=plan["tokens_sha256"],
        input_frontiers=FRONTIERS, context_capacity=262273, output_tokens=128, outputs_matching=128,
        binaries={arm: {"sha256": data["sha256"], "build": data["identity"]["build_id"],
                        "source_plan": data["source_plan"]} for arm, data in plan["assets"].items()},
        bands=depth_bands(trials), **compare(trials, "abba", FRONTIERS))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    print(json.dumps(report(cli.parse_args().evidence), indent=2, sort_keys=True, allow_nan=False))
