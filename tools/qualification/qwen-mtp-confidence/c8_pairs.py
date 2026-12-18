#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reproduce the two-build Halo C8 comparison from raw per-user receipts."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
from statistics import median

from c1_attention import release
from c1_release import pressure
from c8_retained import ORDER, PLAN_RELEASE, id_hash, rebuild
from report import check, read, sha

RUN = "g01-c8-physical-pairs-20261216-r1"
PLAN = "6e725f58ed1348bd5afae134996b1e0ecdf9d030136a42bff61d0460fa2feb38"
ORIGINAL = "g01-c8-reference-audit-20261216-r1"
BUILD = "g01-c8-binary-bridge-20261216-r1"
PREVIOUS = dict(strong_sha256="2b18568b3fd7a6ab7e9e6292d8e9478c4e5c4ba48a2f040f21fbc9c89d1fcd5d",
                release_sha256="f3debf99b9c136e5ba6042153b7985faab8e4b226e494e95b4e222bf97530622")
ARMS = ("prior", "bench")
COUNTS = dict(prefill=65536, decode=1024, wall=1024)


def order(model, *, reverse=False):
    check(model in ("q2", "q4"), "unknown model")
    for index, suffix in enumerate(ORDER):
        prior_first = (index % 2 == 0) == (model == "q2")
        for arm in (ARMS if prior_first != reverse else ARMS[::-1]):
            yield f"{model}-{suffix}-{arm}"


def clocks(sample, *, prompt_tokens=8192):
    check(prompt_tokens in (2048, 8192), "unsupported prompt length")
    trace = sample["diagnostics"]
    pp = trace["prefill_sizes"]
    check(trace["valid"] and sample["output_tokens"] == 1024 and sample["users"] == 8
          and not sample["warmup"] and sum(x["calls"] for x in pp) == 8*(prompt_tokens//2048)
          and sum(x["tokens"] for x in pp) == 8*prompt_tokens
          and sum(x["duration_ns"] for x in pp) == trace["prefill_ns"], "wrong PP population")
    times = dict(prefill=trace["prefill_ns"], decode=trace["decode_ns"], wall=sample["wall_ns"])
    check(all(type(t) is int and t > 0 for t in times.values()) and
          times["prefill"] + times["decode"] <= times["wall"], "invalid phase clocks")
    return times


def summarize(group, phase):
    """Use the archive's pooled rate and also expose median, range and matched deltas."""
    result = {}
    for arm in ARMS:
        trial = [row for row in group if row["arm"] == arm]
        check([row["rep"] for row in trial] == ["a", "b"], "missing or reordered trial")
        ns = [row["ns"][phase] for row in trial]
        rates = [1e9*COUNTS[phase]/t for t in ns]
        result[arm] = dict(pooled=2e9*COUNTS[phase]/sum(ns), median=median(rates),
                           low=min(rates), high=max(rates), rates=rates)
    a, b = [result[k] for k in ARMS]
    result["paired_pct"] = [100*(y/x-1) for x,y in zip(a["rates"], b["rates"], strict=True)]
    result["pooled_pct"] = 100*(b["pooled"]/a["pooled"]-1)
    result["screen"] = ("below" if b["high"] < a["low"] else
                        "above" if b["low"] > a["high"] else "overlap")
    return result


def decode_cost(trials, model, arm, *, repetitions=2, mtp_repetitions=None):
    """Pool equal-output cohorts. Count a batch once even if it serves many rows."""
    modes = {}
    if mtp_repetitions is None:
        mtp_repetitions = repetitions
    for mode in ("ar", "mtp"):
        expected = repetitions if mode == "ar" else mtp_repetitions
        samples = [v for v in trials if v["logical"] == model+"-"+mode and v["arm"] == arm]
        check(len(samples) == expected and expected >= 2, "both orders required")
        n = sum(v["dispatches"] for v in samples)
        elapsed = sum(v["ns"]["decode"] for v in samples)
        accepted = sum(v["accepted"] for v in samples)
        proposed = sum(v["drafted"] for v in samples)
        rows = sum(sum(v["calls_by_user"]) for v in samples)
        check(n > 0 and n <= rows and 0 <= accepted <= proposed and
              (proposed > 0) == (mode == "mtp") and rows+accepted == expected*COUNTS["decode"],
              "inconsistent speculative accounting")
        modes[mode] = dict(rows=rows, dispatches=n, accepted=accepted, proposed=proposed,
                           decode_ns=elapsed, mean_ms=elapsed/1e6/n)
    ar, mtp = modes["ar"], modes["mtp"]
    # Normalize AR to the number of MTP cohorts before comparing pooled times.
    equivalent_ar_ns = ar["decode_ns"] * mtp_repetitions / repetitions
    return dict(**modes, break_even_ms=equivalent_ar_ns/1e6/mtp["dispatches"],
                tg_gain_pct=100*(equivalent_ar_ns/mtp["decode_ns"]-1),
                per_cohort_extra_ms=(mtp["decode_ns"]-equivalent_ar_ns)/(mtp_repetitions*1e6))


def prepared_times(jobs):
    """Keep the per-user timer separate from the diagnostic prefill clock."""
    check([job["user"] for job in jobs] == list(range(8)), "wrong prepared row order")
    check(all(job["prefill_scope"] == "prepared_phase_elapsed" and
              type(job["prefill_ns"]) is int and job["prefill_ns"] > 0 for job in jobs),
          "invalid prepared phase")
    return [job["prefill_ns"] for job in jobs]


def compare_rows(log, reference):
    def events(data, kind):
        return [r for r in data if r["event"] == kind]
    check(events(log, "input") == events(reference, "input") and
          [row["user"] for row in events(log, "input")] == list(range(8)), "input mismatch")
    actual, original = [events(data, "job") for data in (log, reference)]
    check([row["user"] for row in actual] == [row["user"] for row in original] == list(range(8)),
          "user mismatch")
    counts = ("decode_calls", "mtp_drafted_tokens", "mtp_accepted_tokens")
    matched = drafts = 0
    for job, ref in zip(actual, original, strict=True):
        check(len(job["output_ids"]) == len(ref["output_ids"]) == 128 and
              job["finish"] == "length" and job["prompt_tokens"] == job["prefill_tokens"] == 8192
              and job["prefill_calls"] == 4 and job["cached_tokens"] == job["checkpoint_replayed_tokens"] == 0
              and job["decode_calls"]+job["mtp_accepted_tokens"] == 128, "row work changed")
        matched += job["output_ids"] == ref["output_ids"]
        drafts += all(job[k] == ref[k] for k in counts)
    return matched, drafts, actual


def rebuild_trial(remote, archived, step, historical, reviewed):
    name = step["name"]
    model, mode, rep, arm = name.split("-")
    args = step["argv"].copy()
    check(args[-2:] == ["--thinking", "on"] and Path(args[0]).name == arm
          and step["env"] == historical["env"], "incompatible arguments")
    args = args[:-2]
    args[0] = historical["argv"][0]
    for flag in ("--tokens-file", "--output"):
        pos = args.index(flag)+1
        check(Path(args[pos]).name == ("tokens.json" if flag == "--tokens-file" else name+".jsonl"),
              "wrong artifact")
        args[pos] = historical["argv"][pos]
    check(args == historical["argv"], "different workload")
    def rows(path):
        return [json.loads(row) for row in path.read_bytes().splitlines()]
    ref = rows(archived/(historical["name"]+".jsonl"))
    log = rows(remote/(name+".jsonl"))
    equal, drafts, jobs = compare_rows(log, ref)
    check(equal == reviewed["exact_rows"] and (drafts == 8) == reviewed["drafts_match"] and
          reviewed["outputs"] == [id_hash(j["output_ids"]) for j in jobs], "unreconciled streams")
    sample, = [line for line in log if line["event"] == "sample"]
    ns = clocks(sample)
    for key, tokens in COUNTS.items():
        check(reviewed[key] == 1e9*tokens/ns[key], "wrong phase denominator")
    calls = sample["decode_batches"]+sample["decode_single_calls"]
    check(calls > 0 and sum(j["decode_calls"] for j in jobs) ==
          sample["decode_batch_rows"]+sample["decode_single_calls"], "unreconciled executor rows")
    status = read(remote/(name+"-exit.json"))
    startup, = [line for line in log if line["event"] == "core_ready"]
    # One OS sample per process, including startup. Keep it outside the PP denominator.
    host = pressure(status)
    counters = host["system_delta"]
    for field in ("pswpin","pgscan_direct","pgsteal_kswapd"):
        counters[field] = status["vm_after"]["counters"][field] - status["vm_before"]["counters"][field]
        check(counters[field] >= 0, "counter reset")
    return dict(name=name, arm=arm, logical=model+"-"+mode, rep=rep, ns=ns, identical=equal,
                matching_counts=drafts, peak_cpu_mc=host["peak_cpu_mc"], dispatches=calls,
                ready_ns=startup["load_to_ready_ns"], system_delta=counters,
                prepared_ns_by_user=prepared_times(jobs),
                lowest_available_bytes=host["lowest_available_bytes"],
                calls_by_user=[j["decode_calls"] for j in jobs],
                accepted=sum(j["mtp_accepted_tokens"] for j in jobs),
                drafted=sum(j["mtp_drafted_tokens"] for j in jobs),
                outputs=reviewed["outputs"], elapsed_s=status["seconds"],
                scalar_attention=reviewed["dispatch"], log_sha256=sha(remote/(name+".jsonl")))


def comparison(evidence, scope, pin, previous, *, reverse):
    remote = scope/"remote"
    plan, review, record = release(scope, pin, previous)
    proof = read(evidence/BUILD/"proof.log")
    check(plan["historical"] == PLAN_RELEASE and sha(evidence/BUILD/"proof.log") == plan["proof"]
          and sha(evidence/BUILD/"device.log") == plan["device"] and
          sha(scope/"offline-review.json") == sha(remote/"review.stdout")
          and sha(Path(__file__).with_name("c8_pair_review.py")) == plan["review_sha256"]
          and sha(scope/"window.py") == plan["runner_sha256"], "missing bridge receipts")
    versions = {}
    for arm, source, parent in (("prior","bridge","old"), ("bench","new","current_parent")):
        x = plan["assets"][arm]
        check(x["sha256"] == proof["images"][source]["binary"] and
              proof["images"][source][".hip_fatbin"] == proof["images"][parent][".hip_fatbin"],
              "changed GPU image")
        versions[arm] = dict(build=x["identity"]["build_id"], binary=x["sha256"])
    steps = plan["work"][2:]
    check([s["name"] for s in steps] == [*order("q2", reverse=reverse), *order("q4", reverse=reverse)],
          "wrong pair ordering")
    verified = {row["name"]: row for pair in review["trials"].values() for row in pair}
    trials, archived_rates = [], {}
    for folder in PLAN_RELEASE:
        archived = evidence/ORIGINAL/"receipts"/folder
        original = read(archived/"plan.json")
        model = original["benchmark"]["model"]
        old = rebuild(archived)
        check(original["model_assets"] == plan["model_assets"] and
              plan["tokens_sha256"] == old["token_digest"], "different models or corpus")
        archived_rates[model] = old["rates"]
        ref = {s["name"]:s for s in original["work"]}
        for step in steps:
            if step["name"].startswith(model+"-"):
                name = step["name"]
                trials.append(rebuild_trial(remote, archived, step, ref[name.rsplit("-", 1)[0]], verified[name]))
    check(len(trials) == 16 and max(t["peak_cpu_mc"] for t in trials) <= 100000, "scope")
    summary = {}
    for cell in ("q2-ar","q2-mtp","q4-ar","q4-mtp"):
        group = [t for t in trials if t["logical"] == cell]
        summary[cell] = {k:summarize(group, k) for k in COUNTS}
    costs = {model:{arm:decode_cost(trials, model, arm) for arm in ARMS} for model in ("q2","q4")}
    return dict(window=record, versions=versions, corpus=plan["tokens_sha256"], archived=archived_rates,
                decode_cost=costs,
                matched=sum(t["identical"] for t in trials), matching_counts=sum(t["matching_counts"] for t in trials),
                summary=summary, trials=trials, protocol="C8 simultaneous FAIR, 8 x PP8192 chunk2048 TG128, cache off")


def report(evidence):
    return comparison(evidence, evidence/RUN, PLAN, PREVIOUS, reverse=False)


def table(data):
    lines = ["| Model | Mode | PP A / B | TG A / B | TG range B | Wall TG A / B |",
             "| --- | --- | ---: | ---: | ---: | ---: |"]
    for key in ("q2-ar","q2-mtp","q4-ar","q4-mtp"):
        cell = data["summary"][key]
        def pair(k):
            return " / ".join(f"{cell[k][arm]['pooled']:.2f}" for arm in ARMS)
        b = cell["decode"]["bench"]
        span = f"{b['low']:.2f}–{b['high']:.2f}"
        model,mode = key.upper().split("-")
        lines.append(f"| {model} | {mode} | {pair('prefill')} | {pair('decode')} | {span} | {pair('wall')} |")
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence",type=Path)
    parser.add_argument("--table", action="store_true")
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    result = report(args.evidence)
    if args.check_table:
        check(table(result) in args.check_table.read_text(), "physical C8 table drift")
    print(table(result) if args.table else json.dumps(result, indent=2, sort_keys=True))
