#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconstruct the Spark QSA ABBA increments. Read private local receipts only."""
import argparse
import json
from pathlib import Path
from statistics import median

from spark_qsa_walk import verify_build, walk
from spark_release import digest, release, require

FRONTIERS = (129024, 131072, 133120)
ORDER = [["off-a", "OFF"], ["on-a", "ON"], ["on-b", "ON"], ["off-b", "OFF"]]


def contrast(values):
    off = (values[0], values[3])
    on = (values[1], values[2])
    differences = [b-a for a, b in zip(off, on)]
    spread = abs(off[0]-off[1])
    return dict(off=off, on=on, median_off=median(off), median_on=median(on),
                off_spread=spread, paired_delta=differences,
                paired_percent=[100*d/a for d, a in zip(differences, off)],
                both_above_off_spread=min(differences) > spread)


def compare(plan, files):
    require(plan["cases"] == ORDER and plan["reserve_gib"] == 6 and
            digest(files["corpus.txt"].encode()) == plan["corpus_sha256"], "plan mismatch")
    verify_build(plan, files)
    build = plan["command"]
    require("spark-serial-slots.cmake" in build and "spark-qsa-device" not in build
            and "cupti" not in build.lower(), "unexpected profiler")
    arms = []
    common = None
    for name, mode in ORDER:
        require("QSA_" not in files[name+".stderr"], "profile output")
        arm, clocks = walk(plan, files, name, mode, FRONTIERS)
        fields = {k: arm.pop(k) for k in ("witness", "restore", "policy")}
        if common is None:
            common = fields
        require(common == fields, "output, logits, policy or restore mismatch")
        arms.append(dict(name=name, option=mode, times=clocks, **arm))
    audit = json.loads(files["review.json"])
    require(audit["matched_protocol"] and audit["one_active_request"]
            and audit["state_slots"] == 8, "window review")
    summary = []
    for i, (depth, review) in enumerate(zip(FRONTIERS, audit["points"], strict=True)):
        samples = [arm["times"][i] for arm in arms]
        pp = [r["new_tokens"]*1e9/r["pp_ns"] for r in samples]
        tg = [128e9/r["tg_ns"] for r in samples]
        require(review["frontier"] == depth and review["pp"] == pp and review["tg"] == tg
                and all(review["exact"].values()), "in-window rate or exactness mismatch")
        summary.append(dict(frontier=depth, new_tokens=samples[0]["new_tokens"],
                            role="setup" if i == 0 else "increment", pp=contrast(pp), tg=contrast(tg)))
    return dict(**common, arms=arms, summary=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    parser.add_argument("device", type=Path, help="Preceding CUPTI receipt exported by spark_qsa_trace.py")
    args = parser.parse_args()
    plan, files, info = release(args.scope)
    binaries = info["binaries_sha256"]
    require(info["exit"] == 0 and set(binaries) == {"slots-OFF", "slots-ON"}
            and len(set(binaries.values())) == 2, "exit or binary identity")
    result = compare(plan, files)
    device = json.loads(args.device.read_bytes())
    require(plan["predecessor_plan"] == device["plan_sha256"]
            and plan["registry_sha256"] == device["registry_sha256"]
            and plan["commit"] == device["commit"] and plan["source_sha256"] == device["source_sha256"]
            and plan["corpus_sha256"] == device["corpus_sha256"]
            and device["policy"] == result["policy"] and device["witness"][-1] == result["witness"][-1],
            "diagnostic and unprofiled frontier mismatch")
    info.update(**result, reserve_gib=plan["reserve_gib"], active_requests=1, state_slots=8,
                model=device["model"], mode="AR", context=262144, chunk=2048, output=128,
                predecessor_plan=plan["predecessor_plan"], corpus_sha256=plan["corpus_sha256"],
                measurement_contract="corpus-walk-v2", eligibility=plan["criterion"],
                timing="Unprofiled. PP excludes checkpoint, restore, replay and model loading. "
                       "Each decode starts after its prefill and any checkpoint. "
                       "The first point is setup. No fixed2K, C8 or task quality claim.")
    print(json.dumps(info, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
