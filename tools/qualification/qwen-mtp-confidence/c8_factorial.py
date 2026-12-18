#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Rebuild the four C8 Q2 prompt configurations from eight MTP cohorts."""
import argparse
import json
from pathlib import Path
from statistics import median

import c8_dispatch
import c8_modes
import c8_pairs
from report import check, read, sha

PLAN = "e86077bc81d76c193b9b48ae37ddf7682cc20c2521168321574839d2de71cf11"
RUN = "g01-c8-q2-prefill-factorial-20261216-r1"
BUILD = "g01-c8-q2-prefill-build-20261216-r1"
PREVIOUS = dict(strong_sha256="751077752c81254fa6cdb381adff9dbb710269c05785c504ce6e18a0536a2870",
                release_sha256="d251fc95ddac0345830a87887d7314df9acb0c9179f44456aeb93bea95b56501")
FLAGS = ("LIE_DIAG_QWEN_Q2_MTP_C8_PANEL16", "LIE_DIAG_QWEN_Q2_MTP_C8_HC")
LABELS = ("Off", "Panel16", "HC", "Both")
ORDER = (0, 1, 3, 2, 2, 3, 1, 0)
NAMES = tuple(f"q2-mtp-{letter}-bench" for letter in "abcdefgh")


def controls(source, plan):
    def relocate(value):
        return json.loads(json.dumps(value).replace("/"+source["label"]+"/", "/"+plan["label"]+"/"))
    for field in ("tokens_sha256", "model_assets", "boot_id", "expected",
                  "storage", "cpu_limit_mc", "minimum_available_memory_bytes"):
        check(source[field] == plan[field], "changed "+field)
    reference = relocate(source["work"][1])
    check(plan["orders"] == list(ORDER) and len(plan["work"]) == 9
          and plan["work"][0] == relocate(source["work"][0]), "invalid scope")
    flags = {}
    for step, name, mask in zip(plan["work"][1:], NAMES, ORDER, strict=True):
        expected = reference["argv"].copy()
        i = expected.index("--output")+1
        expected[i] = str(Path(expected[i]).with_name(name+".jsonl"))
        flags[name] = {key: str((mask >> index) & 1) for index, key in enumerate(FLAGS)}
        check(step == dict(reference, name=name, argv=expected, env={**reference["env"], **flags[name]}),
              "unmatched command or switch")
    return flags


def group(trials, mask):
    retained = [t for t, m in zip(trials, ORDER, strict=True) if m == mask]
    result = {}
    for phase, tokens in c8_pairs.COUNTS.items():
        durations = [t["ns"][phase] for t in retained]
        check(all(type(n) is int and n > 0 for n in durations), "invalid clock")
        rates = [1e9*tokens/n for n in durations]
        result[phase] = dict(rates=rates, pooled=2e9*tokens/sum(durations),
                             median=median(rates), spread_pct=100*(max(rates)/min(rates)-1))
    return result


def compare(base, candidate):
    verdict = {}
    for phase in c8_pairs.COUNTS:
        left, right = base[phase], candidate[phase]
        verdict[phase] = dict(paired_pct=[100*(b/a-1) for a, b in zip(left["rates"], right["rates"], strict=True)],
                              pooled_pct=100*(right["pooled"]/left["pooled"]-1))
    return verdict


def summarize(trials):
    check(tuple(t["name"] for t in trials) == NAMES, "unexpected order")
    for t in trials:
        check(t["logical"] == "q2-mtp" and t["arm"] == "bench" and
              0 < t["peak_cpu_mc"] <= 100000 and t["identical"] == t["matching_counts"] == 8,
              "unmatched replay")
        for field in ("outputs", "calls_by_user", "accepted", "drafted", "scalar_attention"):
            check(t[field] == trials[0][field], "changed "+field)
    groups = {label:group(trials, mask) for mask, label in enumerate(LABELS)}
    effects = {}
    # Use the same time denominator for the simple effects with the other switch held on.
    for a, b in ((0, 1), (0, 2), (0, 3), (2, 3), (1, 3)):
        effect = compare(groups[LABELS[a]], groups[LABELS[b]])
        if a == 0:
            effect["further_validation"] = (min(effect["prefill"]["paired_pct"]) > 0
                and effect["prefill"]["pooled_pct"] > 1.26 and effect["decode"]["pooled_pct"] >= -1.83)
        effects[LABELS[a]+" to "+LABELS[b]] = effect
    return dict(groups=groups, effects=effects, matched=sum(t["identical"] for t in trials),
                matching_counts=sum(t["matching_counts"] for t in trials))


def report(evidence):
    scope = evidence/RUN
    plan, review, record = c8_pairs.release(scope, PLAN, PREVIOUS)
    previous = evidence/c8_dispatch.RUN/"remote"
    check(sha(previous/"plan.json") == c8_dispatch.PLAN and
          sha(previous/"release.json") == PREVIOUS["release_sha256"] and
          sha(previous/"strong-closure.json") == PREVIOUS["strong_sha256"], "wrong release")
    control = evidence/c8_modes.RUN/"plan.json"
    check(sha(control) == c8_modes.PLAN, "wrong control")
    source = read(control)
    flags = controls(source, plan)
    build = evidence/BUILD
    isa = read(build/"isa.log")
    executable = plan["assets"]["bench"]
    check(sha(build/"isa.log") == plan["device"] and sha(build/"selector-manifest.sha256") == plan["proof"]
          and isa["control"] == source["assets"]["bench"]["sha256"] and isa["code_and_descriptors"]
          and isa["candidate"] == executable["sha256"] and isa["entries"] == 1381 and isa["images"] == 47
          and executable["identity"] == dict(source["assets"]["bench"]["identity"],
                    build_id="7fa4b0386eb6dc4bf1e347d5a8b6e0949b92d310"), "wrong provider")
    data = c8_modes.replay(scope, plan, review, NAMES, flags=flags)
    return dict(window=record, device=isa, order=list(ORDER), **data, **summarize(data["trials"]))


def table(data):
    lines = ["| Selectors | PP forward / reverse | PP pooled | PP vs off | TG forward / reverse | TG pooled | TG vs off |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for label in LABELS:
        row = [label]
        for phase in ("prefill", "decode"):
            v = data["groups"][label][phase]
            row += [" / ".join(f"{r:.2f}" for r in v["rates"]), f"{v['pooled']:.2f}"]
            row.append("control" if label == "Off" else
                       f"{data['effects']['Off to '+label][phase]['pooled_pct']:+.2f}%")
        lines.append("| "+" | ".join(row)+" |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    result = report(args.evidence)
    if args.check_table:
        check(table(result) in args.check_table.read_text(), "C8 switch table drift")
    print(table(result) if args.table else json.dumps(result, indent=2, sort_keys=True))
