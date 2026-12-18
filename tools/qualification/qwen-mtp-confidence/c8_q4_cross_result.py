# SPDX-License-Identifier: MIT
"""Reconcile per-slice PLE waits and host submissions with both native controls."""
import json
from pathlib import Path
from statistics import median
import sys

import c8_q4_cross as cross
import c8_q4_prompt_result as native
from c8_q4_prompt import digest, require

PLAN = "543596ad9b73f85249db864e2c198583b42c01e39a0813549b1b2fea4dac8a61"


def paired(a, b):
    pairs = []
    for i, (x, y) in enumerate(zip(a, b, strict=True)):
        require(x["user"] == y["user"] == i and x["enabled"] != y["enabled"], "slot mask")
        off, on = (y, x) if x["enabled"] else (x, y)
        delta = {key: on[key] - off[key] for key in ("call_ns", "wait_ns", "outside_wait_ns")}
        require(delta["wait_ns"] + delta["outside_wait_ns"] == delta["call_ns"], "wait accounting")
        pairs.append(delta)
    require(len(pairs) == 8, "eight pairs")
    return dict(deltas=pairs, faster=sum(p["call_ns"] < 0 for p in pairs),
                faster_outside_wait=sum(p["outside_wait_ns"] < 0 for p in pairs),
                median_delta_ns={k: median(p[k] for p in pairs) for k in pairs[0]})


def report(evidence):
    reference = native.report(evidence)["windows"][-1]
    data = native.window(evidence, cross.reviewer(), PLAN, reference["label"],
                         cross.source().encode(), phase_scores=False)
    probes = Path(__file__).parent/"seed_peers"
    require(data["binaries"]["native"] == reference["binaries"]["bench"] and
            data["binaries"]["probe"] == digest(probes/"c8-prompt.c") and
            data["binaries"]["ple"] == digest(probes/"ple-intervals.c") and
            all(data[k] == reference[k] for k in ("inputs", "hip", "source")), "diagnostic identity")
    for name, run in data["runs"].items():
        control = reference["runs"][name]
        run["matches"] = sum(x == y for x, y in zip(control["outputs"], run["outputs"], strict=True))
        run["same_counts"] = all(run[k] == control[k] for k in ("batches", "singles", "counts"))
    pairs = {mode: paired(*(data["runs"][f"{mode}-on-{arm}"]["chunks"] for arm in "ab"))
             for mode in ("ar", "mtp")}
    data.update(schema="g01.q4.c8.cross.v1", promoted=False, diagnostic=True,
                reference=reference["receipt"]["plan"], pairs=pairs)
    return data


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, sort_keys=True))
