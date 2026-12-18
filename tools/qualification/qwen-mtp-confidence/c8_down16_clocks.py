#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Rebuild ordinary eight-user phase rates after the separate verifier audit."""
import argparse
import json
from pathlib import Path
from statistics import median
import subprocess
import sys

from c1_attention import release
from c1_hc_quality import device_payload
import c8_credit_result
import c8_down16_result as gate
import c8_multi_result as historical
import c8_pairs
import c8_serial_compare as serial
from report import check, read, sha

PLAN = "e85131ae6c49235cc21f3c5f1c070317571995d1c118f33d55f45bb44068d285"
RUN = "g01-q2-c8-wide-clock-20261218-r1"
ARMS = ("ar", "mtpnarrow", "mtpdown16")
LABELS = ("AR", "Narrow MTP", "Narrow MTP + joined down")
ORDER = "RABBARBAABR"


def order():
    return [f"q2-{ARMS['RAB'.index(arm)]}-{ORDER[:i+1].count(arm)}-bench"
            for i, arm in enumerate(ORDER)]


def controls(reference, plan):
    """The same AR and narrow MTP commands, changing just the verifier switch."""
    check(all(plan[k] == reference[k] for k in ("tokens_sha256", "model_assets", "expected")),
          "workload mismatch")
    steps = plan["work"][1:]
    check([s["name"] for s in steps] == order(), "unbalanced cohort order")
    for step in steps:
        key = step["name"]
        arm = key.split("-")[1]
        ref_name = "q2-ar-1-bench" if arm == "ar" else "q2-mtpnarrow-1-bench"
        ref, = (r for r in reference["work"] if r["name"] == ref_name)
        expected = json.loads(json.dumps(ref).replace(historical.RUN, RUN).replace(ref_name, key))
        expected["env"][gate.SWITCH] = str(int(arm == ARMS[2]))
        check(step == expected, "different command or options")


def trial(rows, reviewed):
    def event(tag):
        row, = [s for s in rows if s["event"] == tag]
        return row

    check(all(event(t)["scheduler_policy"] == "cold-exclusive" for t in ("identity", "core_ready")),
          "different scheduler")
    jobs = sorted([s for s in rows if s["event"] == "job"], key=lambda r: r["user"])
    check([j["user"] for j in jobs] == list(range(8))
          and all(j["prefill_calls"] == 4 and j["prefill_tokens"] == 8192
                  and j["cached_tokens"] == j["checkpoint_replayed_tokens"] == 0
                  and 0 <= j["queue_ns"] < j["first_token_ns"] <= j["total_ns"]
                  for j in jobs), "unexpected prompt work or timing")
    times = c8_pairs.clocks(event("sample"))
    service = reviewed["decode_service"]
    key = reviewed["name"]
    check(service["duration_ns"] == times["decode"] and reviewed["prefill"] == 65536e9/times["prefill"]
          and reviewed["decode"] == 1024e9/times["decode"]
          and reviewed["wall"] == 1024e9/times["wall"], "different denominators")
    check(reviewed["exact_rows"] == 8 and reviewed["drafts_match"], "output or draft drift")
    return dict(name=key, ns=times, service_ns=service["duration_ns"], executor_calls=service["calls"],
                calls_by_user=[v[0] for v in reviewed["counts"]], accepted=reviewed["accepted"],
                drafted=reviewed["drafted"], queue_ns=[j["queue_ns"] for j in jobs],
                first_token_ns=[j["first_token_ns"] for j in jobs])


def summarize(trials):
    """Count each shared interval once and keep phase gains independent."""
    check([t["name"] for t in trials] == order(), "unbalanced cohort order")
    phases, service, waits = {}, {}, {}
    for arm, n in zip(ARMS, (3, 4, 4), strict=True):
        group = [t for t in trials if t["name"].split("-")[1] == arm]
        check(all((t["executor_calls"], t["accepted"], t["drafted"]) ==
                  ((135, 0, 0) if arm == "ar" else (99, 330, 686)) for t in group),
              "different decode work")
        phases[arm] = serial.clocks(group, n)
        service[arm] = serial.service(arm, group)
        waits[arm] = {key: [median(column) for column in zip(*(t[key] for t in group), strict=True)]
                      for key in ("queue_ns", "first_token_ns")}
    effects = serial.compare(phases[ARMS[1]], phases[ARMS[2]])
    for row in effects.values():
        values = row["paired_pct"]
        row.update(wins=sum(x > 0 for x in values), median_pct=median(values),
                   ab_pct=median([values[0], values[3]]), ba_pct=median(values[1:3]))
    # Same 1024 output tokens for every cohort. Sum batch time once across
    # users, then compare per-cohort means despite the unequal arm counts.
    ar_ns = service["ar"]["service_ns"]/3
    for arm in ARMS[1:]:
        item = service[arm]
        mean_calls = item["calls"]/4
        item["ar_parity_ms_per_call"] = ar_ns/mean_calls/1e6
        item["cohort_delta_vs_ar_ms"] = (item["service_ns"]/4-ar_ns)/1e6
    return dict(phases=phases, service=service, effects=effects, median_by_user=waits,
                speed_screen=c8_credit_result.screen(effects))


def report(evidence):
    root, prior, old = (evidence/name for name in (RUN, gate.RUN, historical.RUN))
    remote = root/"remote"
    witness = gate.report(evidence)
    reference, _, _ = release(old, historical.PLAN)
    plan, review, record = release(root, PLAN, witness["release"])
    check(plan["qualification"]["predecessor_plan"] == gate.PLAN
          and plan["qualification"]["source"] == witness["build"] ==
          plan["assets"]["bench"]["identity"]["build_id"], "different build")
    controls(reference, plan)
    receipt = root/"bench-compact.json"
    check(sha(receipt) == plan["qualification"]["bench_receipt"]
          and device_payload(remote/"bench", read(receipt)) ==
          device_payload(prior/"remote/probe", read(prior/"probe-compact.json")),
          "different observer and ordinary device images")
    replay = subprocess.check_output([sys.executable, "-B", remote/"review.py", remote, PLAN])
    check(replay == (remote/"review.stdout").read_bytes() and review["matched_ar_mtp_rows"] == 8,
          "review mismatch")
    trials = []
    for key in order():
        path = remote/(key+".jsonl")
        row = trial(list(map(json.loads, path.read_bytes().splitlines())), review["trials"][key])
        check(row["name"] == key, "changed trial name")
        trials.append(dict(row, sha256=sha(path)))
    return dict(scope=RUN, build=witness["build"], release=record, probe_plan=gate.PLAN,
                tokens_sha256=plan["tokens_sha256"], scheduler_policy="cold-exclusive",
                matched_output_ids=11*1024, trials=trials, **summarize(trials))


def table(data):
    lines = ["| Q2 C8 at 8K | Runs | Pooled PP | Aggregate TG | Wall output |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for arm, label in zip(ARMS, LABELS, strict=True):
        clocks = data["phases"][arm]
        n = len(clocks["decode"]["rates"])
        rates = " | ".join(f"{clocks[k]['pooled']:.2f}" for k in ("prefill", "decode", "wall"))
        lines.append(f"| {label} | {n} | {rates} |")
    return "\n".join(lines)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("--check-table", type=Path)
    args = cli.parse_args()
    data = report(args.evidence)
    if args.check_table:
        check(table(data) in args.check_table.read_text(), "incorrect published rates")
    print(json.dumps(data, sort_keys=True, indent=2))
