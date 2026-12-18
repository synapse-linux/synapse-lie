#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reproduce the 8K handoff from the sealed cohorts, without timing the observer."""
import argparse
import json
from pathlib import Path
import subprocess
import sys

from c1_attention import release
from c1_hc_quality import device_payload
import c8_down16_clocks as previous
from c8_drain import batches, counts, load
from c8_resume8k import ARMS, commands
from c8_width_probe import costs
import q2_resume_report as short
from report import check, read, sha

PLAN = "ff5fd7cb17f8e6d905b465ddd3b8a107f9dd8b5481162726e9bc9aef56891b23"
RUN = "g01-q2-c8-transition8k-20261218-r1"


def controls(evidence):
    """The earlier fixtures exercise both acceptance and rejection before going solo."""
    runs = short.report(evidence)["windows"]
    result = []
    for index, expected in ((2, 1), (3, 0)):
        row = runs[short.WINDOW+str(index)]
        event, = row["on"]["events"]
        check(event["previous_accepted"] == expected and event["drafted"] == 1
              and not row["original_failure"], "wrong short transition")
        result.append(dict(event, plan=row["seal"]["plan_sha256"]))
    return result


def report(evidence):
    base = previous.gate
    ref, prior, root = (evidence/name for name in (base.RUN, previous.RUN, RUN))
    source, control, baseline = release(ref, base.PLAN)
    old, _, predecessor = release(prior, previous.PLAN, baseline)
    plan, review, record = release(root, PLAN, predecessor)
    remote = root/"remote"
    config = plan["qualification"]
    check(config["inputs_plan"] == base.PLAN and config["predecessor_plan"] == previous.PLAN
          and config["source"] == plan["assets"]["probe"]["identity"]["build_id"]
          == old["qualification"]["source"] == source["qualification"]["source"],
          "wrong provenance")
    check(all(plan[k] == old[k] == source[k] for k in ("tokens_sha256", "expected", "model_assets"))
          and plan["work"][1:] == commands(source["work"][1], base.RUN, RUN), "changed workload")
    for d, p, name in ((root, plan, "probe"), (ref, source, "probe"), (prior, old, "bench")):
        path = d/(name+"-compact.json")
        check(sha(path) == p["qualification"][name+"_receipt"], "changed image inventory")
        proof = read(path)
        payload = device_payload(d/"remote"/name, proof)
        if d == root:
            original = payload
        check(len(proof["objects"]) == 47 and original == payload, "changed device images")
    replay = subprocess.check_output([sys.executable, "-B", remote/"review.py", remote, PLAN])
    reference = control["controls"][0]
    check(review["diagnostic_only"] and replay == (remote/"review.stdout").read_bytes()
          and review["outputs"] == reference["outputs"]
          and review["frontiers"] == reference["frontiers"], "different review, IDs or prompt state")
    jobs, _ = load(ref/"remote/q2-mtpnarrow-0-probe.jsonl")
    outputs = [j["output_ids"] for j in jobs]
    rows = {}
    for arm in ARMS:
        receipt = review["controls"][arm]
        path = remote/f"q2-mtp-{arm}-probe.jsonl"
        jobs, service = load(path)
        lines = path.with_suffix(".stderr").read_text().splitlines()
        costs(lines, jobs, service)
        calls, grants, vector = batches(lines, True)
        check([j["output_ids"] for j in jobs] == outputs and len(calls) == service["calls"]
              and counts(jobs) == receipt["counts"] and grants == review["grants"],
              "different physical result or schedule")
        tail = [emitted[0] for users, emitted in calls[93:] if users == (5,)]
        solo = [j["mtp_drafted_tokens"]-n for j, n in zip(jobs, vector, strict=True)]
        check(tail == receipt["solo_tokens"] and sum(tail) == 8 and
              all(n == 0 for i, n in enumerate(solo) if i != 4) and
              sum(tail)-len(tail) <= solo[4] <= len(tail), "wrong proposal accounting")
        rows[arm] = dict(calls=len(calls), cold_prompts=len(grants),
                         chunks=sum(len(g["chunk_ends"]) for g in grants),
                         next_widths=[g["width"] for g in grants], user5_solo_drafted=solo[4],
                         user5_solo_accepted=sum(tail)-len(tail), solo_tokens=tail,
                         total_drafted=sum(j["mtp_drafted_tokens"] for j in jobs),
                         total_accepted=sum(j["mtp_accepted_tokens"] for j in jobs),
                         transition=receipt["markers"], trace_sha256=sha(path.with_suffix(".stderr")))
    check({s: rows["fixed"][s] for s in rows["fixed"] if s != "trace_sha256"} ==
          {s: rows["auto"][s] for s in rows["auto"] if s != "trace_sha256"}, "different controls")
    return dict(scope=RUN, build=config["source"], release=record, inputs=plan["tokens_sha256"],
                timing_claim=False, prompts_matching=len(reference["frontiers"]),
                matching_output_ids=len(rows)*8*128, short_controls=controls(evidence), arms=rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    print(json.dumps(report(cli.parse_args().evidence), sort_keys=True, indent=2))
