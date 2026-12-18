#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reproduce the 8K C8 comparison. Keep traced service and ordinary clocks separate."""
import argparse
import json
from pathlib import Path

from c1_attention import release
import c8_credit_result as short
import c8_fixed_2k as fixed
import c8_multi_credit as gate
import c8_width_probe as probe
from c8_width_result import summarize
from report import check, read, sha

PLAN = "0a1a1dd1f31fa3138652a10b0cd5990b44f28c8f9a9666c86b47acacf06e91f0"
RUN = "g01-q2-c8-narrow-8k-20261217-r1"


def check_inputs(root, plan):
    evidence = root.parent
    prior, original = evidence/short.RUN, evidence/fixed.previous.RUN
    config = plan["qualification"]
    check(sha(prior/"plan.json") == config["predecessor_plan"] == short.PLAN and
          sha(original/"plan.json") == config["inputs_plan"] == fixed.previous.PLAN,
          "unexpected predecessors")
    for path in (prior, original):
        ref = read(path/"plan.json")
        check(all(ref[k] == plan[k] for k in ("boot_id", "model_assets", "cpu_limit_mc", "storage"))
              and ref["qualification"]["source"] == config["source"], "different build or machine")
    assets = {}
    for kind, source in (("probe", original), ("bench", prior)):
        old = read(source/"plan.json")["assets"][kind]
        assets[kind] = str(Path(old["path"]).parent)
        check(dict(old, path=old["path"].replace(source.name, RUN)) == plan["assets"][kind],
              "changed executable")
    storage = read(root/"remote"/"storage.json")
    check(storage["method"] == "FICLONE" and storage["changed_bytes"] == 0
          and storage["sources"] == config["clone_sources"] == assets, "different clone sources")
    control = evidence/fixed.integrated.RUN/"plan.json"
    check(sha(control) == plan["source_plan"] == fixed.integrated.PLAN, "unverified 8K controls")
    check(sha(root/"tokens.json") == sha(original/"tokens.json") == plan["tokens_sha256"]
          and sha(root/"observer.c") == config["observer"] == ref["qualification"]["observer"]
          and plan["expected"] == ref["expected"], "wrong input or observer")
    return read(control), fixed.payloads(root, original, plan)


def stage_totals(parts):
    """Report throughput within the three traced stages, counting each batch once."""
    check(set(parts) == {"start", "full", "tail"} and
          [row[0] for row in parts["start"]] == list(range(1, 8))
          and parts["full"] and all(row[0] == 8 for row in parts["full"])
          and parts["tail"] and all(0 < row[0] < 8 for row in parts["tail"]),
          "unexpected grouping")
    total = {}
    for label, rows in parts.items():
        check(all(width <= tokens <= 2*width and ns > 0 for width, tokens, ns in rows),
              "invalid batch")
        item = summarize(rows)
        item["rows"] = sum(row[0] for row in rows)
        item["rate"] = item["tokens"]*1e9/item["ns"]
        total[label] = item
    check(sum(v["tokens"] for v in total.values()) == 1024, "incomplete emission")
    return total


def traced(remote, review):
    details = {}
    for arm in fixed.ARMS:
        name = f"q2-{arm}-0-probe"
        rows = [json.loads(row) for row in (remote/(name+".jsonl")).read_bytes().splitlines()]
        jobs = [r for r in rows if r["event"] == "job"]
        sample, = [r for r in rows if r["event"] == "sample"]
        parts = probe.costs((remote/(name+".stderr")).read_text().splitlines(), jobs,
                            sample["decode_service"])
        check(parts == review["probes"][name]["costs"], "different batch clocks")
        details[arm] = stage_totals(parts)
    return details


def parity(trials):
    """The measured AR mean is the time available for the same 1024 output IDs."""
    def totals(arm):
        group = [t for t in trials if t["name"].split("-")[1] == arm]
        check(group and all(t["service_ns"] == t["ns"]["decode"] for t in group),
              "decode and service scopes differ")
        return (sum(t["service_ns"] for t in group)/len(group),
                sum(t["executor_calls"] for t in group)/len(group))
    ar, _ = totals("ar")
    result = {}
    for arm in ("mtp", "mtpnarrow"):
        elapsed, calls = totals(arm)
        check(calls > 0, "missing calls")
        result[arm] = dict(calls=calls, mean_ms=elapsed/1e6/calls,
                           parity_ms=ar/1e6/calls, cohort_delta_ms=(elapsed-ar)/1e6)
    return result


def phase_changes(trials):
    """Mean B minus A service cost in ms for equal-work, balanced ordinary cohorts."""
    check([t["name"] for t in trials] == fixed.order(), "unbalanced cohort order")
    signs = {"ar": 0, "mtp": -1, "mtpnarrow": 1}

    def delta(phase):
        return sum(signs[t["name"].split("-")[1]]*t["ns"][phase] for t in trials)

    pp, tg, wall = (delta(name) for name in ("prefill", "decode", "wall"))
    return dict(prefill=pp/4e6, decode=tg/4e6, other=(wall-pp-tg)/4e6, wall=wall/4e6)


def report(evidence):
    root, prior = evidence/RUN, evidence/short.RUN
    remote = root/"remote"
    plan, review, record = release(root, PLAN, read(prior/"post-release.json"))
    control, images = check_inputs(root, plan)
    script = gate.prior_review(evidence)
    check(script == (remote/"review.py").read_text(), "different reviewer")
    ns = {"__name__": "offline"}
    exec(compile(script, "review.py", "exec"), ns)
    check(ns["review_modes"](remote, PLAN) == review, "independent review did not reproduce")
    turns = fixed.audit_turns(remote, review["probes"], prompt_tokens=8192)
    trials = fixed.ordinary_trials(remote, plan, review, control, RUN, prompt_tokens=8192)
    stats = fixed.summary(trials, prompt_tokens=8192)
    return dict(window=record, build=plan["qualification"]["source"], images=images,
                remote_review_exit=0, credit_differences=review["credit_differences"],
                tokens_sha256=plan["tokens_sha256"], turns=turns, paired_calls=review["pairs"],
                same_logits=review["same_logits"], same_mtp_state=review["same_mtp_state"],
                matching_rows=review["matched_ar_mtp_rows"], trials=trials, **stats,
                speed_screen=short.screen(stats["effects"]), promoted=False,
                diagnostic=traced(remote, review), service_parity=parity(trials),
                mean_change_ms=phase_changes(trials))


def table(data):
    return fixed.table(data, prompt_tokens=8192)


def diagnostic_table(data):
    lines = ["| Diagnostic Q2 C8 | Stage | Calls | Emitted tokens | Service ms | Tokens/s |",
             "|---|---|---:|---:|---:|---:|"]
    for arm, label in zip(fixed.ARMS, fixed.LABELS, strict=True):
        for stage in ("start", "full", "tail"):
            part = data["diagnostic"][arm][stage]
            lines.append(f"| {label} | {stage} | {part['calls']} | {part['tokens']} | "
                         f"{part['ns']/1e6:.2f} | {part['rate']:.2f} |")
    return "\n".join(lines)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("--check-table", type=Path)
    args = cli.parse_args()
    data = report(args.evidence)
    if args.check_table:
        text = args.check_table.read_text()
        check(table(data) in text and diagnostic_table(data) in text, "stale table")
    print(json.dumps(data, sort_keys=True, indent=2))
