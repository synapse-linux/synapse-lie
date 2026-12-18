#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile C8 narrow MTP dispatch, exact outputs and disjoint service times."""
import argparse
import json
from pathlib import Path

from c1_attention import release
from c1_hc_quality import device_payload
from c8_integrated_images import images, compare_sections
import c8_integrated_result as baseline
import c8_narrow as narrow
import c8_width_cost as accounting
import c8_width_result as previous
from report import check, read, sha

PLAN = "1b66defd60bd3e30fdc7982798bdad3ea866c752cbc51210caec5a810b5c2d93"
RUN = "g01-q2-gdn-narrow-20261217-r1"


def verify_images(before, after, plan):
    check(sha(after/"images.json") == plan["qualification"]["images"]
          and sha(after/"probe-compact.json") == plan["build_receipt_sha256"]
          and sha(before/"observer.c") == sha(after/"observer.c") == plan["qualification"]["observer"],
          "wrong device receipts")
    links = []
    for folder in (before, after):
        proof = read(folder/"probe-compact.json")
        check(proof["sha256"] == read(folder/"plan.json")["assets"]["probe"]["sha256"], "wrong probe")
        links.append(images(device_payload(folder/"remote/probe", proof), proof))
    count = 0
    for (a, old), (b, new), hashes in zip(*links, read(after/"images.json"), strict=True):
        check(a == b, "image order")
        same = compare_sections(old, new)
        check([same[".text"], same[".note"]] == hashes[2:], "different code or metadata")
        count += 1
    check(count == 47, "missing device images")
    return count


def split(costs):
    """Count each batch once. Keep the unmodified next calls visible for flush costs."""
    rows = [r for k in ("start", "full", "tail") for r in costs[k]]
    check([len(costs[k]) for k in ("start", "full", "tail")] == [7, 77, 15], "stage lengths")
    groups = dict(first=[1], rising=range(2, 8), full=range(8, 84), transition=[84],
                  falling=[85, 86, 87, 89, 92], mixed=[88, 90, 91, 93], final=range(94, 100))
    check(sorted(i for indices in groups.values() for i in indices) == list(range(1, 100)),
          "incomplete partition")
    check(all(1 <= width <= 8 and width <= tokens <= 2*width and ns > 0
              for width, tokens, ns in rows), "invalid accounting")
    return {key: previous.summarize([rows[i-1] for i in indices]) for key, indices in groups.items()}


def report(evidence):
    base, prior, scope = (evidence/name for name in (baseline.RUN, previous.RUN, RUN))
    remote = scope/"remote"
    check(sha(base/"plan.json") == baseline.PLAN and sha(prior/"plan.json") == previous.PLAN,
          "changed controls")
    plan, review, record = release(scope, PLAN, read(prior/"post-release.json"))
    parent = read(base/"plan.json")
    check(plan["work"] == narrow.commands(parent, plan["assets"]["probe"]["path"], RUN)
          and plan["source_plan"] == baseline.PLAN and plan["qualification"]["predecessor_plan"] == previous.PLAN,
          "unexpected protocol")
    for key in ("tokens_sha256", "model_assets", "expected", "boot_id", "cpu_limit_mc", "storage"):
        check(plan[key] == parent[key], "changed "+key)
    count = verify_images(prior, scope, plan)
    check(sha(prior/"review.py") == read(prior/"plan.json")["review_sha256"], "changed prior review")
    script = narrow.reviewer((prior/"review.py").read_text())
    check(script == (remote/"review.py").read_text() and sha(remote/"review.py") == plan["review_sha256"],
          "changed independent review")
    ns = {"__name__": "local_narrow"}
    exec(compile(script, "narrow-review.py", "exec"), ns)
    check(ns["review_modes"](remote, PLAN) == review, "local and remote review disagree")
    reference = (prior/"remote/q2-mtp-1-probe.stderr").read_text().splitlines()
    sections = baseline.control.typed_sections(reference, 135)
    results = []
    for name in narrow.ORDER:
        path = remote/(name+".stderr")
        lines = path.read_text().splitlines()
        check(baseline.control.typed_sections(lines, 135) == sections, "prefill section drift")
        rows = baseline.first.rows(remote, name)
        jobs = [r for r in rows if r["event"] == "job"]
        sample, = [r for r in rows if r["event"] == "sample"]
        ledger = accounting.ledger(jobs, sample, accounting.timeline(lines))
        trial = review["trials"][name]
        costs = review["probes"][name]["costs"]
        stages = split(costs)
        batches = [r for key in ("start", "full", "tail") for r in costs[key]]
        if results:
            check([r[:2] for r in batches] == [r[:2] for r in results[0]["batches"]],
                  "changed width or token count by call")
        total = sum(v["ns"] for v in stages.values())
        check(total == trial["decode_service"]["duration_ns"]
              and sum(v["tokens"] for v in stages.values()) == 1024, "incomplete clock")
        results.append(dict(name=name, log_sha256=sha(path), stages=stages, service_ns=total, batches=batches,
                            paired=len(review["paired_calls"][name]), ledger=ledger,
                            accepted=trial["accepted"], proposed=trial["drafted"],
                            exact_rows=trial["exact_rows"]))
    return dict(window=record, build=plan["qualification"]["source"], images=count,
                observer_only=True, probes=results)


def table(data):
    trials = data["probes"]
    rows = ["| Service (ms) | Off 1 | On 1 | On 2 | Off 2 | On minus off 1 | On minus off 2 |",
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for k in ("first", "rising", "full", "transition", "falling", "mixed", "final", "total"):
        values = [t["service_ns"] if k == "total" else t["stages"][k]["ns"] for t in trials]
        values.extend([values[1]-values[0], values[2]-values[3]])
        rows.append("| "+k+" | "+" | ".join(f"{n/1e6:.2f}" for n in values)+" |")
    return "\n".join(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    data = report(args.evidence)
    if args.check_table:
        check(args.check_table.read_text().count(table(data)) == 1, "stale table")
    print(table(data) if args.table else json.dumps(data, sort_keys=True, indent=2))
