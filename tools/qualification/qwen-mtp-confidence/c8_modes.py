#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Fixed-build, counterbalanced C8 AR vs MTP. Recompute from the original JSONL."""
import argparse
import json
from pathlib import Path
from statistics import median

import c8_pairs as pairs
import c8_start as startup
from report import check, read, sha

PLAN = "6127dc915354a4ed609ae1fd1af13a1ad92d865d4989d6787c38ebf244287baf"
RUN = "g01-c8-q2-mode-order-20261216-r1"
PREVIOUS = dict(strong_sha256="b58010e440ea63630178e3201db23021e64163ad1e30ea3e04a4a90c4df57b2e",
                release_sha256="dc41ec584bc32d61fcfcea3360df29a44feab0351f193313e4bff53ee1da3ecf")
ORDER = (("mtp", "ar"), ("ar", "mtp"), ("ar", "mtp"), ("mtp", "ar"))
MODES = ("ar", "mtp")


def names():
    return [f"q2-{mode}-{rep}-bench" for rep, pair in zip("abcd", ORDER, strict=True)
            for mode in pair]


def controls(source, plan):
    """Treat the executable, physical IDs and all flags except --mtp as fixed."""
    for field in ("tokens_sha256", "model_assets", "proof", "device", "boot_id", "expected",
                  "storage", "cpu_limit_mc", "minimum_available_memory_bytes"):
        check(source[field] == plan[field], "changed "+field)
    def relocated(value):
        return json.loads(json.dumps(value).replace("/"+source["label"]+"/", "/"+plan["label"]+"/"))
    check(plan["assets"] == dict(bench=relocated(source["assets"]["bench"])), "changed build")
    parent = {step["name"]:relocated(step) for step in source["work"]}
    check(plan["work"][0] == parent["preflight-bench"] and
          [s["name"] for s in plan["work"][1:]] == names(), "wrong mode order")
    common = None
    for step in plan["work"][1:]:
        name = step["name"]
        mode = name.split("-")[1]
        ref = parent[f"q2-{mode}-a-bench"]
        def normalize(item):
            argv = item["argv"].copy()
            index = argv.index("--output")+1
            check(Path(argv[index]).name == item["name"]+".jsonl", "unexpected output path")
            argv[index] = str(Path(argv[index]).parent/"trial.jsonl")
            check(argv.count("--mtp") == int(mode == "mtp"), "wrong MTP flag")
            if mode == "mtp":
                argv.remove("--mtp")
            return argv, item["env"]
        actual = normalize(step)
        check(normalize(ref) == actual and (common is None or actual == common), "mode confounder")
        common = actual


def rates(trials, phase):
    group = {}
    for mode in MODES:
        clocks = [t["ns"][phase] for t in trials if t["logical"] == "q2-"+mode]
        check(len(clocks) == 4 and all(type(n) is int and n > 0 for n in clocks), "bad phase clocks")
        values = [1e9*pairs.COUNTS[phase]/t for t in clocks]
        group[mode] = dict(rates=values, pooled=4e9*pairs.COUNTS[phase]/sum(clocks),
                           median=median(values), low=min(values), high=max(values),
                           spread_pct=100*(max(values)/min(values)-1))
    a, m = group["ar"], group["mtp"]
    group["paired_pct"] = [100*(y/x-1) for x, y in zip(a["rates"], m["rates"], strict=True)]
    group["pooled_pct"] = 100*(m["pooled"]/a["pooled"]-1)
    group["disjoint_loss"] = m["high"] < a["low"] and all(v < 0 for v in group["paired_pct"])
    group["first_minus_second_pct"] = [
        100*(trials[i+1]["ns"][phase]/trials[i]["ns"][phase]-1) for i in range(0, 8, 2)]
    return group


def summarize(trials):
    check([t["name"] for t in trials] == names(), "unexpected paired population")
    for t in trials:
        check(t["logical"]+"-"+t["rep"]+"-"+t["arm"] == t["name"]
              and len(t["outputs"]) == 8 and t["outputs"] == trials[0]["outputs"]
              and t["identical"] == t["matching_counts"] == 8, "changed outputs or counts")
        check(t["peak_cpu_mc"] <= 100000 and t["scalar_attention"] == trials[0]["scalar_attention"],
              "temperature or attention path changed")
    costs = pairs.decode_cost(trials, "q2", "bench", repetitions=4)
    phases = {k:rates(trials, k) for k in pairs.COUNTS}
    return dict(phases=phases, decode_cost=costs, matched=sum(t["identical"] for t in trials),
                matching_counts=sum(t["matching_counts"] for t in trials))


def report(evidence):
    scope = evidence/RUN
    parent = evidence/startup.RUN
    plan, review, record = pairs.release(scope, PLAN, PREVIOUS)
    check(sha(parent/"plan.json") == startup.PLAN, "wrong control")
    controls(read(parent/"plan.json"), plan)
    trials = replay(scope, plan, review, names())
    return dict(window=record, **trials, **summarize(trials["trials"]))


def replay(scope, plan, review, expected_names, *, flags=None):
    """Rebuild the eight physical Q2 trials against the same archived corpus."""
    remote = scope/"remote"
    evidence = scope.parent
    check(sha(scope/"offline-review.json") == sha(remote/"review.stdout")
          and review["matched_rows"] == 64 and review["exact"] and review["exact_drafts"]
          and review["timings_ok"], "independent review")
    checked = {r["name"]:r for group in review["trials"].values() for r in group}
    check(len(checked) == 8 and set(checked) == set(expected_names), "missing reviewed trial")
    folders = [evidence/pairs.ORIGINAL/"receipts"/name for name in pairs.PLAN_RELEASE]
    archived, = [f for f in folders if read(f/"plan.json")["benchmark"]["model"] == "q2"]
    original = read(archived/"plan.json")
    check(plan["tokens_sha256"] == pairs.rebuild(archived)["token_digest"] and
          original["model_assets"] == plan["model_assets"], "changed archive")
    reference = {s["name"]:s for s in original["work"]}
    trials = []
    for step in plan["work"][1:]:
        name = step["name"]
        mode, rep = name.split("-")[1:3]
        old = "q2-"+mode+"-"+("a" if rep in "ac" else "b")
        ref = reference[old]
        if flags is not None:
            check(not ref["env"].keys() & flags[name].keys(), "overridden baseline flags")
            ref = dict(ref, env={**ref["env"], **flags[name]})
        trial = pairs.rebuild_trial(remote, archived, step, ref, checked[name])
        trial["observations"] = startup.telemetry(remote, trial, plan)
        trials.append(trial)
    stages = startup.row_stages(remote, trials)
    build = plan["assets"]["bench"]
    return dict(build=build["identity"]["build_id"], binary=build["sha256"],
                corpus=plan["tokens_sha256"], trials=trials, row_stages=stages)


def table(data):
    lines = ["| Pair | Order | AR PP | MTP PP | PP change | AR TG | MTP TG | TG change |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for i, label in enumerate(("1", "2", "3", "4", "Pooled")):
        row = [label, " → ".join(ORDER[i]).upper() if i < 4 else "All eight"]
        for phase in ("prefill", "decode"):
            v = data["phases"][phase]
            for mode in MODES:
                value = v[mode]["rates"][i] if i < 4 else v[mode]["pooled"]
                row.append(f"{value:.2f}")
            pct = v["paired_pct"][i] if i < 4 else v["pooled_pct"]
            row.append(f"{pct:+.2f}%")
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
        check(table(result) in args.check_table.read_text(), "mode order table drift")
    print(table(result) if args.table else json.dumps(result, indent=2, sort_keys=True))
