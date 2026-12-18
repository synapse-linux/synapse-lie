#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile Q4 walk waits on the sparse-DPP production GPU image. Offline only."""
import argparse
import json
from itertools import combinations
from pathlib import Path
from statistics import median

import replay as survey
from decode_pairs import load
from timeline import audit
import c1_q4_mtp_repeat as repeated
from c1_attention import release
from report import read, sha

RUN = "g01-q4-mtp-walk-waits-20261217-r1"
BUILD = "g01-q4-mtp-walk-waits-build-20261217-r1"
PLAN = "bf9cfe24796c3300509a72835acce4df075c4a4a137ede0502f93c5415da07b5"
ARMS = ("control", "quad")
MS = 1_000_000


def contrast(a, b, phase):
    """Compare equal selectors. Keep small and negative differences visible."""
    clock = phase+"_ns"
    if a[clock] > b[clock]:
        a, b = b, a
    wait = "pp_wait_ns" if phase == "pp" else "exposed_ns"
    effect = survey.contrast(a[clock], b[clock], a[wait], b[wait], 50)
    return dict(fast=a["trial"], slow=b["trial"], large=effect["elapsed_ns"] >= 100*MS,
                **effect)


def polls(samples, start, end):
    """Only observations fully inside the monotonic interval count."""
    window = []
    previous = 0
    for sample in samples:
        _, _, reads, _, busy, hz, left, right = sample
        audit(previous <= left <= right, "poll order")
        previous = right
        if start <= left and right <= end:
            audit(0 <= busy <= 100 and hz > 0 and reads >= 0, "sensor range")
            window.append((busy, hz, reads))
    if not window:
        return None
    return dict(n=len(window), busy=median(v[0] for v in window),
                hz=median(v[1] for v in window),
                read_bytes=window[-1][2]-window[0][2] if len(window) > 1 else None)


def summarize(calls, events, samples):
    audit(len(calls) == len(events) > 0, "call count")
    for call, event in zip(calls, events, strict=True):
        begin, end = event[2:4]
        audit(end-begin == call["service"] and
              begin <= call["ticket"]["start"] <= call["ticket"]["end"] <= end,
              "unbound interval")
    def total(field):
        return sum(c[field] for c in calls)
    def tickets(field):
        return sum(c["ticket"][field] for c in calls)
    return dict(calls=len(calls), tokens=total("emitted"), service_ns=total("service"),
                stream_ns=total("stream"), graph_ns=sum(c["graph"] or 0 for c in calls),
                graphs=total("timed"), exposed_ns=tickets("exposed"), cold_ns=tickets("cold"),
                cold_reads=tickets("cold_reads"), reads=tickets("jobs"),
                long_cold_ns=total("long_cold"), blocks=tickets("blocks"),
                sensors=polls(samples, events[0][2], events[-1][3]))


def inspect(remote, key, plan, reviewed):
    trial = key.removeprefix("timing-q4-mtp-")
    points = survey.instrumented(remote, key, plan, read(remote/"tokens.json"), reviewed)
    clocks = load(remote, key.removeprefix("timing-q4-"), points)
    status = read(remote/(key+"-exit.json"))
    samples = status["io_samples"]
    events = [json.loads(s[7:]) for s in (remote/(key+".stderr")).read_text().splitlines()
              if s.startswith("G01_TG ")]
    result = []
    for i, (point, calls) in enumerate(zip(points, clocks, strict=True), 1):
        block, events = events[:len(calls)], events[len(calls):]
        split = next(j for j, c in enumerate(calls) if c["position"] == 2048*i+64)
        halves = [summarize(calls[k:l], block[k:l], samples)
                  for k, l in ((0, split), (split, len(block)))]
        audit([p["tokens"] for p in halves] == [64, 64], "split inside burst")
        stats = summarize(calls, block, samples)
        audit(stats["service_ns"] + point["tg_outside_ns"] == point["tg_ns"] and
              stats["graph_ns"] == point["graph_ns"] and stats["graphs"] == point["graph_count"]
              and stats["exposed_ns"] == point["tg_reads"]["exposed"], "inconsistent clocks")
        pp = point["pp"]
        result.append(dict(trial=trial, depth=2048*i, pp_ns=point["pp_ns"],
                           pp_wait_ns=pp["wait_ns"], pp_survey_ns=pp["survey_ns"],
                           pp_missing=pp["missing"], pp_blocks=pp["blocks"],
                           tg_ns=point["tg_ns"], halves=halves, **stats))
    audit(not events, "unbound decode calls")
    return result, clocks


def pairs(runs, phase, reservations=None, requests=None):
    for arm in ARMS:
        members = [r for r in runs if r["trial"].startswith(arm+"-")]
        audit(len(members) == 4, "incomplete selector")
        for a, b in combinations(members, 2):
            pair = contrast(a, b, phase)
            pair["matched"] = (phase == "pp" or reservations is None or
                               reservations[a["trial"]] == reservations[b["trial"]])
            if requests is not None:
                pair["same_reads"] = requests[a["trial"]] == requests[b["trial"]]
            yield pair


def differences(a, b):
    """Keep reservation changes explicit and require identical generation."""
    audit(len(a) == len(b), "call count mismatch")
    offsets, credits = [], []
    for x, y in zip(a, b, strict=True):
        audit(all(x[k] == y[k] for k in ("position", "emitted", "drafted", "accepted")),
              "different decode path")
        if x["reserved"] != y["reserved"]:
            credits.append([x["position"], x["reserved"], y["reserved"]])
        if x["offsets"] != y["offsets"]:
            offsets.append(x["position"])
    return offsets, credits

def retained(root, source, plan):
    remote = root/"remote"
    before = read(remote/"admission.json")["storage"]
    after = read(root/"settled-check.log")
    policy = plan["retention"]
    for snapshot in (before, after):
        repeated.first.capacity(policy, snapshot, stage_mib=80, scratch_mib=0)
    info = read(remote/"storage.json")
    used = repeated.first.inventory(remote)
    audit(used <= policy["max_run_bytes"] and
          after["campaign_bytes"] == before["campaign_bytes"]+used and
          before["available_bytes"] == info["before_bytes"], "campaign bytes")
    audit(info["method"] == "FICLONERANGE" and info["quota"] == policy["ssd_max_bytes"] == 0
          and info["source"] == policy["source"] == read(source/"plan.json")["assets"]["bench"]["path"]
          and policy["source_release"] == sha(source/"release.json")
          and policy["source_strong"] == sha(source/"strong-closure.json")
          and policy["source_sha256"] == sha(source/"bench"), "source custody")
    n = policy["shared_bytes"]
    audit(n == info["shared_bytes"] == 0x26bb000, "shared size")
    with (source/"bench").open("rb") as a, (remote/"bench").open("rb") as b:
        a.seek(policy["source_offset"])
        b.seek(policy["stage_offset"])
        for size in range(0, n, 1 << 20):
            count = min(n-size, 1 << 20)
            data = a.read(count)
            audit(len(data) == count and b.read(count) == data, "shared bytes differ")
    return dict(inventory_bytes=used, shared_bytes=n, admission=before, settled=after)


def report(evidence):
    root, build = evidence/RUN, evidence/BUILD
    remote = root/"remote"
    previous = repeated.report(evidence)
    plan, review, record = release(root, PLAN, previous["window"])
    orig = read(evidence/repeated.first.RUN/"plan.json")
    past = read(evidence/survey.RUN/"plan.json")
    proof = read(build/"proof.json")
    asset = plan["assets"]["bench"]
    image = read(evidence/repeated.build.BUILD/"proof.json")["binaries"]["bench"]["hip"]
    audit(plan["build_receipt_sha256"] == sha(build/"proof.json")
          and sha(root/"window.py") == plan["runner_sha256"]
          and sha(root/"submit.py") == plan["submit_sha256"]
          and sha(root/"offline-review.json") == sha(remote/"review.stdout")
          and proof["image"] == image and proof["observed"] == asset["sha256"]
          and proof["production"] == previous["executable"]
          and proof["identity"] == asset["identity"] == orig["assets"]["bench"]["identity"]
          == read(remote/"preflight-bench.stdout")
          and all(sha(survey.HERE/k) == v for k, v in proof["clocks"].items()), "observer identity")
    audit(plan["token_count"] == 8192 and plan["label"] == RUN
          and not plan["rehearsal"] and plan["qualification"]["diagnostic"]
          and all(plan[k] == past[k] for k in ("archived_outputs","expected_counts",
                                               "tokens_sha256","model_assets"))
          and plan["archived_outputs"][0] == orig["archived_outputs"]["q4"]
          and plan["model_assets"] == orig["model_assets"]
          and plan["reference_plan_sha256"] == repeated.first.PLAN
          and plan["historical_plan_sha256"] == survey.PLAN, "walk protocol")
    ref = next(w for w in past["work"] if w["name"] == "timing-q4-mtp-current-a")
    runs, clocks = [], []
    for step, control in zip(plan["work"], orig["work"][:9], strict=True):
        name = step["name"]
        repeated.environment(step, read(remote/(name+"-command.json"))["env"])
        audit(name == control["name"] and step["env"] == control["env"], "changed arm")
        if name == "preflight-bench":
            continue
        audit(step["argv"] == [s.replace(survey.RUN, RUN).replace(ref["name"], name)
                               for s in ref["argv"]], "changed workload")
        rows, calls = inspect(remote, name, plan, review["runs"][name])
        runs.append(rows)
        clocks.append(calls)
    phases = read(remote/"strong-closure.json")["phases"]
    peak = max(x["peak_cpu_mc"] for x in phases.values())
    audit(len(runs) == 8 and peak <= plan["cpu_limit_mc"] and
          all(not x.get("sampled_profiler_bytes") for x in phases.values()), "limits")
    depths = []
    for i, arms in enumerate(zip(*runs, strict=True)):
        changed = {arm["trial"]:differences(clocks[0][i], seq[i]) for arm, seq in zip(arms, clocks, strict=True)}
        credits = {k: v[1] for k, v in changed.items()}
        requests = {arm["trial"]: [c["offsets"] for c in seq[i]]
                    for arm, seq in zip(arms, clocks, strict=True)}
        depths.append(dict(depth=(i+1)*2048, offsets_vs_first={k:v[0] for k,v in changed.items()},
                           reservations_vs_first=credits, trials=arms,
                           pp=list(pairs(arms, "pp")), tg=list(pairs(arms, "tg", credits, requests))))
    return dict(window=record, peak_cpu_mc=peak, source=previous["build"], image=image,
                observer=asset["sha256"], exact_ids=4096, diagnostic=True,
                storage=retained(root, evidence/repeated.build.RUN/"remote", plan), depths=depths)


def table(data):
    lines = ["| Depth | Phase | Range (ms) | Reader wait (ms) | Same-arm gaps ≥100 ms | Wait majority |",
             "|---|---|---:|---:|---:|---:|"]
    for row in data["depths"]:
        for key in ("pp","tg"):
            def bounds(metric):
                values = [r[metric]/MS for r in row["trials"]]
                return f"{min(values):.1f}–{max(values):.1f}"
            matched = [p for p in row[key] if p["matched"]]
            notable = [p for p in matched if p["large"]]
            wait = "pp_wait_ns" if key == "pp" else "exposed_ns"
            lines.append(f'| {row["depth"]} | {key.upper()} | {bounds(key+"_ns")} | {bounds(wait)} | '
                         f'{len(notable)}/{len(matched)} | {sum(p["majority"] for p in notable)} |')
    lines += ["", "| Depth | Selector | Missing pages | PP remainder (ms) | GPU graphs (ms) |",
              "|---|---|---:|---:|---:|"]
    for row in data["depths"]:
        for arm in ARMS:
            selected = [r for r in row["trials"] if r["trial"].startswith(arm+"-")]
            pages = [r["pp_missing"] for r in selected]
            remaining = [(r["pp_ns"]-r["pp_wait_ns"]-r["pp_survey_ns"])/MS for r in selected]
            graph = [r["graph_ns"]/MS for r in selected]
            lines.append(f'| {row["depth"]} | {arm} | {min(pages)}–{max(pages)} | '
                         f'{min(remaining):.1f}–{max(remaining):.1f} | {min(graph):.1f}–{max(graph):.1f} |')
    return "\n".join(lines)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("--table", action="store_true")
    cli.add_argument("--check-table", type=Path)
    args = cli.parse_args()
    data = report(args.evidence)
    if args.check_table:
        audit(args.check_table.read_text().count(table(data)) == 1, "missing or repeated wait table")
    print(table(data) if args.table else json.dumps(data, indent=2))
