#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Rebuild one isolated C8 Q2 deferred GDN comparison with its paired AR controls."""
import argparse
import json
from pathlib import Path
from statistics import median

import c8_gdn_model
import c8_modes
import c8_pairs as pairs
import c8_selector_trace as trace
import c8_start
from q2_ssd_row_report import check_space
from report import check, read, sha

PLAN = "eccf892bebce0cce05c2f8093011383746ce72aaaa2ac9f8fe348f66d157fb66"
RUN = "g01-q2-gdn-c8-recovery-20261216-r1"
PREVIOUS = dict(strong_sha256="d7ee01f8476d740e7c9b2e4998412ee499fcea57a614cf757d7692de036c0354",
                release_sha256="7ac48842054b10cb0907a1a65bb4a9fdb5d1e843cb8ddd924c4acc66bec26ab0")
ORDER = ("witness", "ar", "off", "on", "on", "off", "ar")
NAMES = tuple(f"q2-{'ar' if v == 'ar' else 'mtp'}-{letter}-bench"
              for v, letter in zip(ORDER, ("witness", *"abcdef"), strict=True))
PAIR = "LIE_DIAG_QWEN_GDN_PAIR"
WITNESS = "LIE_DIAG_QWEN_BATCH_WITNESS"


def flags(variant):
    return {PAIR: str(int(variant in ("witness", "on"))),
            WITNESS: str(int(variant == "witness")),
            "LIE_DIAG_QWEN_MTP_TARGET_PREFILL": "1",
            "LIE_DIAG_QWEN_Q2_MTP_C8_PANEL16": "1", "LIE_DIAG_QWEN_Q2_MTP_C8_HC": "1"}


def controls(source, plan):
    def relocate(value):
        return json.loads(json.dumps(value).replace("/"+source["label"]+"/", "/"+plan["label"]+"/"))
    check(plan["orders"] == list(ORDER) and len(plan["work"]) == 1+len(ORDER)
          and plan["work"][0] == relocate(source["work"][0]), "invalid execution order")
    parent = {step["name"]: step for step in source["work"]}
    for step, name, variant in zip(plan["work"][1:], NAMES, ORDER, strict=True):
        base = relocate(parent["q2-"+name.split("-")[1]+"-a-bench"])
        argv = base["argv"]
        idx = argv.index("--output")+1
        argv[idx] = str(Path(argv[idx]).with_name(name+".jsonl"))
        check(step == dict(base, name=name, env={**base["env"], **flags(variant)}),
              "workload or selector drift")


def check_lines(lines, diagnostic):
    if diagnostic:
        return c8_gdn_model.witness(lines)
    check(not any("LIE_QWEN_GDN_PAIR " in s or "_BATCH_WITNESS " in s for s in lines),
          "instrumented timing")
    return 0


def group(trials, variant, order=ORDER):
    result = {}
    selected = [t for t, mode in zip(trials, order, strict=True) if mode == variant]
    for phase, tokens in pairs.COUNTS.items():
        durations = [t["ns"][phase] for t in selected]
        check(len(durations) >= 2 and all(type(n) is int and n > 0 for n in durations),
              "expected repeated cohorts per arm")
        rates = [1e9*tokens/n for n in durations]
        result[phase] = dict(ns=durations, rates=rates, median=median(rates),
                             pooled=len(rates)*1e9*tokens/sum(durations),
                             spread_pct=100*(max(rates)/min(rates)-1))
    return result


def verify_trials(trials, names, order):
    check(tuple(t["name"] for t in trials) == names, "unexpected comparison order")
    for t, mode in zip(trials, order, strict=True):
        check(t["logical"] == ("q2-ar" if mode == "ar" else "q2-mtp") and t["arm"] == "bench"
              and 0 < t["peak_cpu_mc"] <= 100000 and t["identical"] == t["matching_counts"] == 8,
              "unmatched row or temperature")
        reference = trials[1 if mode == "ar" else 0]
        check(t["outputs"] == trials[0]["outputs"] and len(t["outputs"]) == 8
              and t["scalar_attention"] == trials[0]["scalar_attention"]
              and all(t[k] == reference[k] for k in ("calls_by_user", "accepted", "drafted")),
              "changed output, attention or proposal accounting")


def summarize(trials, names=NAMES, order=ORDER):
    verify_trials(trials, names, order)
    check(order[:2] == ("witness", "ar") and order[-1] == "ar"
          and all(set(order[i:i+2]) == {"off", "on"} for i in range(2, len(order)-1, 2)),
          "expected adjacent timing pairs between two AR controls")
    groups = {mode: group(trials, mode, order) for mode in ("ar", "off", "on")}
    costs = {mode: pairs.decode_cost([t for t, v in zip(trials, order, strict=True)
                                     if v in ("ar", mode)], "q2", "bench",
                                     mtp_repetitions=order.count(mode)) for mode in ("off", "on")}
    effects = {}
    for phase in pairs.COUNTS:
        left, right = groups["off"][phase], groups["on"][phase]
        effects[phase] = dict(median_pct=100*(right["median"]/left["median"]-1),
                              paired_pct=[100*(b/a-1) for a,b in zip(left["rates"],right["rates"],strict=True)])
    advance = (min(effects["decode"]["paired_pct"]) > 0 and effects["decode"]["median_pct"] > 1.83
               and effects["prefill"]["median_pct"] >= -1.26
               and median(groups["on"]["wall"]["ns"]) <= median(groups["off"]["wall"]["ns"]))
    return dict(groups=groups, effects=effects, cost=costs, further_validation=advance,
                matched=sum(t["identical"] for t in trials))


def report(evidence):
    scope = evidence/RUN
    remote = scope/"remote"
    plan, review, record = pairs.release(scope, PLAN, PREVIOUS)
    src = evidence/c8_modes.RUN/"plan.json"
    previous = evidence/trace.RUN/"remote"
    check(sha(src) == c8_modes.PLAN and sha(previous/"plan.json") == trace.PLAN, "wrong control")
    source = read(src)
    controls(source, plan)
    for field in ("tokens_sha256", "model_assets", "boot_id", "expected", "storage",
                  "cpu_limit_mc", "minimum_available_memory_bytes"):
        check(source[field] == plan[field], "changed "+field)
    before = read(previous/"plan.json")["assets"]["bench"]
    bench = plan["assets"]["bench"]
    budget = plan["retention"]
    storage = read(remote/"storage.json")
    check(sha(previous/"release.json") == budget["source_release"] and
          sha(previous/"strong-closure.json") == budget["source_strong"] and
          storage["source"] == budget["source"] == before["path"] and
          storage["method"] == "FICLONE" and storage["before_bytes"] >= budget["min_free_bytes"] and
          storage["quota"] == budget["ssd_max_bytes"] == budget["stores"] == 0 and
          before == dict(bench, path=before["path"]) and sha(previous/"bench") == bench["sha256"],
          "storage or binary mismatch")
    for label in ("space", "space-settled", "collection"):
        check((scope/(label+".exit")).read_text().strip() == "0", "failed check "+label)
    delta = check_space((scope/"space.log").read_text(), (scope/"space-settled.log").read_text(),
                        budget["min_free_bytes"])
    check(sha(scope/"offline-review.json") == sha(remote/"review.stdout")
          and review["matched_rows"] == 56 and review["exact"] and review["exact_drafts"]
          and review["timings_ok"] and review["witness_verified"]
          and review["full_pairs"] == 76 and review["full_groups"] == 77, "independent gate")
    reviewed = [v for group in review["trials"].values() for v in group]
    checked = {r["name"]: r for r in reviewed}
    check(len(reviewed) == 7 and set(checked) == set(NAMES), "incomplete review")
    archived, = [evidence/pairs.ORIGINAL/"receipts"/n for n in pairs.PLAN_RELEASE if "-q2-" in n]
    original = read(archived/"plan.json")
    ids = read(remote/"tokens.json")[:65536]
    check(pairs.rebuild(archived)["token_digest"] == plan["tokens_sha256"] and
          original["model_assets"] == plan["model_assets"] and
          pairs.id_hash(ids) == plan["qualification"]["physical_sha256"], "archive mismatch")
    reference = {s["name"]:s for s in original["work"]}
    trials = []
    for step, variant in zip(plan["work"][1:], ORDER, strict=True):
        name = step["name"]
        ref = reference["q2-"+name.split("-")[1]+"-a"]
        check(ref["env"].get(WITNESS) == "0" and set(flags(variant)) & ref["env"].keys() == {WITNESS},
              "original selectors")
        baseline = dict(ref, env={**ref["env"], **flags(variant)})
        lines = (remote/(name+".stderr")).read_text().splitlines()
        check_lines(lines, variant == "witness")
        t = pairs.rebuild_trial(remote, archived, step, baseline, checked[name])
        t["observations"] = c8_start.telemetry(remote, t, plan)
        trials.append(t)
    return dict(window=record, build=bench["identity"]["build_id"], binary=bench["sha256"],
                storage=dict(clone=storage["method"], cache_budget_bytes=storage["quota"],
                             home_free_change_bytes=delta),
                inputs=pairs.id_hash(ids), trials=trials, order=ORDER, full_pairs=76,
                **summarize(trials))


def table(data):
    lines = ["| Q2 C8 | PP median | TG median | TG range | Wall median (s) | Mean decode call (ms) |",
             "| --- | ---: | ---: | ---: | ---: | ---: |"]
    for key, label in (("ar","AR"), ("off","MTP ordinary"), ("on","MTP deferred")):
        g = data["groups"][key]
        rates = g["decode"]["rates"]
        cost = data["cost"]["off"]["ar"] if key == "ar" else data["cost"][key]["mtp"]
        lines.append(f'| {label} | {g["prefill"]["median"]:.2f} | {g["decode"]["median"]:.2f} | '
                     f'{min(rates):.2f}–{max(rates):.2f} | {median(g["wall"]["ns"])/1e9:.3f} | '
                     f'{cost["mean_ms"]:.2f} |')
    return "\n".join(lines)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("evidence", type=Path)
    cli.add_argument("--table", action="store_true")
    cli.add_argument("--check-table", type=Path)
    args = cli.parse_args()
    result = report(args.evidence)
    if args.check_table:
        check(table(result) in args.check_table.read_text(), "GDN control table drift")
    print(table(result) if args.table else json.dumps(result, indent=2, sort_keys=True, allow_nan=False))
