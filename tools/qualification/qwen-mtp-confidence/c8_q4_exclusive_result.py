# SPDX-License-Identifier: MIT
"""Replay both Q4 C8 cold-exclusive series and judge each phase independently."""
import json
from pathlib import Path
import sys

import c8_q4_backed_result as backed
import c8_q4_exclusive as exclusive
import c8_q4_prompt_result as native
from c8_q4_prompt import digest, read, require

PLAN = "e377afddbb41bb0d72f79b0732a1a7cfa0e328774189ddf7b514c45a31bd49d4"
PREVIOUS = "g01-q4-c8-http-20261217-r1"
MODES = ("ar", "mtp")


def latency(jobs):
    """Keep admission wait distinct from the direct client's time to first output."""
    require([j["user"] for j in jobs] == list(range(8)), "latency rows")
    for row in jobs:
        require(row.get("queue_timing_valid") is True
                and all(type(row.get(field)) is int
                        for field in ("queue_ns", "first_token_ns", "total_ns"))
                and 0 <= row["queue_ns"] <= row["first_token_ns"] <= row["total_ns"]
                and row["first_token_ns"] > 0, "job clock")
    return {field: [row[field] for row in jobs]
            for field in ("queue_ns", "first_token_ns", "total_ns")}


def compare(runs, reference):
    """Use the earlier sealed-table outputs as controls, never its timing."""
    require(set(runs) == set(exclusive.ORDER), "incomplete crossover")
    series = []
    for order, suffixes in ((exclusive.FIRST, "ab"), (exclusive.SECOND, "cd")):
        # Only the historical pair helpers need the a/b naming convention.
        names = {name: name[:-1]+"ab"[suffixes.index(name[-1])] for name in order}
        local = {key: runs[name] for name, key in names.items()}
        series.append(dict(order=list(order),
                           modes={m: native.summary(local, m) for m in MODES},
                           jobs={m: backed.matched_jobs(local, m) for m in MODES}))
    baseline = reference["ar-off-a"]["outputs"]
    require(len(baseline) == 8, "eight reference users")
    matches = sum(x == y for row in runs.values()
                  for x, y in zip(row["outputs"], baseline, strict=True))
    controls = {}
    for mode in MODES:
        former = reference[mode+"-off-a"]
        rows = [r for key, r in runs.items() if key.startswith(mode+"-")]
        controls[mode] = dict(
            stable_counts=all(r["counts"] == former["counts"] for r in rows),
            same_calls=all((r["batches"], r["singles"]) ==
                           (former["batches"], former["singles"]) for r in rows),
            stream_matches=sum(x == y for row in rows
                               for x, y in zip(row["outputs"], baseline, strict=True)))
    decisions = {m: {phase: controls[m]["stream_matches"] == 64 and controls[m]["stable_counts"]
                     and all(s["modes"][m][phase]["passed"] for s in series)
                     for phase in ("pp", "tg")} for m in MODES}
    jobs = {m: {arm: native.job_times([{"runs": runs}], m, arm) for arm in ("off", "on")}
            for m in MODES}
    return dict(series=series, job_prefill=jobs, ar_control_stream_matches=matches,
                controls=controls, qualifies=decisions)


def report(evidence):
    module = exclusive.reviewer()
    stage = evidence/module.LABEL
    plan = read(stage/"plan.json")
    data = native.window(evidence, module, PLAN, PREVIOUS, exclusive.source().encode(),
                         phase_scores=False)
    reference = backed.report(evidence, repeat=True)
    storage = backed.match_plan(plan, read(evidence/backed.REFERENCE/"remote/plan.json"))
    provider = read(stage/"proof.json")["provider_source"]
    require(provider == reference["source"] and data["hip"] == reference["hip"]
            and data["inputs"] == reference["inputs"] and reference["reused"] == storage
            and tuple(data["receipt"]["order"]) == exclusive.ORDER, "comparison identity")
    for name, run in data["runs"].items():
        path = stage/"remote"/(name+".jsonl")
        require(digest(path) == run["raw"], "cohort receipt changed")
        events = map(json.loads, path.read_bytes().splitlines())
        run["latency"] = latency([row for row in events if row["event"] == "job"])
    data.update(schema="g01.q4.c8.exclusive.v1", promoted=False, policy="cold-exclusive",
                provider_source=provider, reference=reference["receipt"]["plan"], reused=storage,
                **compare(data["runs"], reference["runs"]))
    return data


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, sort_keys=True))
