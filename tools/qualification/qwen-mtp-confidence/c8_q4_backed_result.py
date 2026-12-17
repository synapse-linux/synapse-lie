# SPDX-License-Identifier: MIT
"""Reconcile the native Q4 selector under the retained C8 row-storage policy."""
import json
from pathlib import Path
from statistics import median
import sys

import c8_q4_backed as backed
import c8_q4_prompt_result as native
from c8_q4_prompt import require, read, digest

PLAN = "3f8eba35089abda751a0d0ad1cd0d108fff0aed2a2bba85d428e169737ac8a73"
PREVIOUS = "g01-q4-c8-residency-20261217-r1"
REFERENCE = "g01-c8-physical-pairs-20261216-r1"


def match_plan(plan, historical):
    """Same model file, sealed backing and cache root. The old workload is different."""
    require(plan["boot_id"] == historical["boot_id"] and
            plan["model_assets"]["qwen_q4"] == historical["model_assets"]["qwen_q4"] and
            plan["storage"] == historical["storage"], "Q4 backing identity")
    cache = {w["env"]["XDG_CACHE_HOME"] for w in historical["work"] if w["name"].startswith("q4-")}
    current = {w["env"]["XDG_CACHE_HOME"] for w in plan["work"] if w["name"] in backed.original.ORDER}
    require(len(cache) == 1 and current == cache, "Q4 cache root")
    members = {Path(p).name: s["bytes"] for p, s in plan["storage"].items()}
    require(len(plan["storage"]) == 2 and members == {"data": 102400491520, "receipt": 256}
            and all(Path(p).parents[3] == Path(next(iter(cache))) for p in plan["storage"]),
            "Q4 cache files")
    return members


def matched_jobs(runs, mode):
    """Keep the per-user deltas descriptive. Do not remove slow jobs or change the timing gate."""
    out = []
    for arm in "ab":
        off, on = (runs[f"{mode}-{flag}-{arm}"]["job_prefill_ns"] for flag in ("off", "on"))
        require(len(off) == len(on) == 8 and all(t > 0 for t in off+on), "eight jobs")
        out.extend(y-x for x, y in zip(off, on))
    return dict(faster=sum(t < 0 for t in out), delta_ns=out, median_change_ns=median(out))


def report(evidence):
    stage = evidence/backed.LABEL
    current = read(stage/"plan.json")
    history = evidence/REFERENCE/"remote/plan.json"
    storage = match_plan(current, read(history))
    data = native.window(evidence, backed.reviewer(), PLAN, PREVIOUS, backed.source().encode())
    base = native.report(evidence)["windows"][0]
    require(all(data[k] == base[k] for k in ("source", "binaries", "hip", "inputs")) and
            data["receipt"]["order"] == base["receipt"]["order"], "different native crossover")
    for name, run in data["runs"].items():
        old = base["runs"][name]
        run["matches"] = sum(x == y for x, y in zip(old["outputs"], run["outputs"], strict=True))
        run["same_counts"] = all(run[k] == old[k] for k in ("counts", "batches", "singles"))
    data.update(schema="g01.q4.c8.backed.v1", promoted=False,
                reference=base["receipt"]["plan"], storage_reference=digest(history),
                reused=storage, jobs={mode: matched_jobs(data["runs"], mode) for mode in data["modes"]})
    return data


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, sort_keys=True))
