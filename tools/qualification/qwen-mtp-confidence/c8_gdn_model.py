#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile the GDN verification pair with all eight outputs and the C8 phase clock."""
import argparse
import json
from pathlib import Path
from statistics import median

import c8_gdn
from q4_gate import sealed
from report import check, read, sha

PLAN = "ead2d28cbd5a7c21e88973e01cc31ae64570fff423bd5672e7fb3f342a6289e3"
SOURCE = "9244441dbb8c31f32e334b4079b457eaf4c37b37"
ORDER = ("witness", "control", "off1", "on1", "on2", "off2")
REVERSE_PLAN = "8d9fdae8d6145836c30c14d5dd17b9bbb5d07155f1fe454fbc0211769ff19745"
REVERSE_ORDER = ("offa", "offb", "offc", "on1", "off1", "off2", "on2", "control")


def witness(lines):
    pairs = [i for i, line in enumerate(lines) if line.startswith("LIE_QWEN_GDN_PAIR ")]
    targets = [i for i, line in enumerate(lines) if line.startswith("LIE_QWEN_MTP_BATCH_WITNESS sessions=8 ")]
    check(len(pairs) == 76 and len(targets) == 77, "missing or extra pair witness")
    for pos, index in enumerate(pairs):
        check((pos == 0 or targets[pos-1] < index) and index < targets[pos]
              and lines[index] == "LIE_QWEN_GDN_PAIR sessions=8 positions=16"
              and lines[targets[pos]] == "LIE_QWEN_MTP_BATCH_WITNESS sessions=8 target_rows=16",
              "wrong pair location")
    check(lines[targets[-1]].endswith(" target_rows=15"), "missing ordinary tail")
    return len(pairs)


def job_rows(rows, inputs, outputs):
    jobs = sorted([x for x in rows if x["event"] == "job"], key=lambda x: x["user"])
    physical = sorted([x for x in rows if x["event"] == "input"], key=lambda x: x["user"])
    check(len(jobs) == len(physical) == len(outputs) == 8 and len(inputs) == 65536, "cohort size")
    for i, (x, y) in enumerate(zip(jobs, physical, strict=True)):
        check(x["user"] == y["user"] == i and y["physical_ids"] == inputs[i*8192:(i+1)*8192],
              "physical input mismatch")
        check(x["prefill_chunk"] == x["prefill_capacity"] == 2048
              and x["prompt_tokens"] == x["prefill_tokens"] == 8192
              and x["cached_tokens"] == x["live_cached_tokens"] == x["ssd_cached_tokens"] ==
              x["checkpoint_replayed_tokens"] == x["checkpoint_replay_calls"] == 0, "prefill drift")
        check(x["output_ids"] == outputs[i] and len(x["output_ids"]) == x["output_tokens"] == 128,
              "output mismatch")
        check(0 <= x["mtp_accepted_tokens"] <= x["mtp_drafted_tokens"], "invalid draft counts")
    return [(x["mtp_drafted_tokens"], x["mtp_accepted_tokens"]) for x in jobs]


def compare(results):
    pairs = []
    for i in ("1", "2"):
        a, b = [results[key+i] for key in ("off", "on")]
        pairs.append({k+"_pct": 100*(b[k]/a[k]-1)
                      for k in ("pp", "tg", "prefill_ns", "decode_ns", "wall_ns")})
    medians = {arm: {k: median(results[arm+i][k] for i in ("1", "2"))
                     for k in ("pp", "tg", "prefill_ns", "decode_ns", "wall_ns")}
               for arm in ("off", "on")}
    return dict(pairs=pairs, medians=medians,
                both_faster=all(p["decode_ns_pct"] < 0 for p in pairs),
                candidate_vs_ar_tg_pct=100*(medians["on"]["tg"]/results["control"]["tg"]-1))


def prefill_dispatch(sample):
    """Reconcile the caller's counters. These do not identify device instructions."""
    audit = sample["prefill_attention_dispatch"]
    check(audit["scope"] == "model-cohort-delta" and audit["supported"] and audit["exact"]
          and not audit["pending"] and not audit["overflowed"]
          and audit["confirmed_batches"] == 32 and audit["unconfirmed_batches"] == 0
          and not any(audit["unconfirmed"].values()), "incomplete attention accounting")
    check(audit["confirmed"] == dict(matrix_dense=0, matrix_sparse=0, scalar_dense=96,
          scalar_sparse=288, geometry_refusals=0, mask_pitch_refusals=0, attention_rows=786432),
          "prefill dispatch drift")
    diag = sample["diagnostics"]
    totals = [sum(b[k] for b in diag["prefill_sizes"]) for k in ("calls", "tokens", "duration_ns")]
    check(totals == [32, 65536, diag["prefill_ns"]]
          and diag["owner_ns"] == diag["prefill_ns"] + diag["decode_ns"] + diag["owner_other_ns"],
          "inconsistent phase totals")
    return audit["confirmed"]


def report(base):
    prior = c8_gdn.report(base)
    scope = base/"g01-unified-gdn-c8-20261213-r1"
    build = base/"g01-unified-gdn-c8-build-20261213-r1"
    plan, release, matched = sealed(scope, PLAN, prior["release"])
    proof = plan["build_proof"]
    check(proof == read(build/"masked-build-proof.json") and proof["passed"]
          and proof["identity"]["build_id"] == SOURCE
          and proof["changes_sha256"] == sha(build/"changes.diff")
          and proof["source_inputs_sha256"] == sha(build/"input-hashes.json")
          and proof["host_commands_sha256"] == sha(build/"link-commands.json")
          and proof["hip_commands_sha256"] == sha(build/"recurrent.argv.json")
          and proof["isa_sha256"] == sha(build/"compare-isa.json")
          and proof["cohort_sha256"] == release["binary_sha256"] == sha(build/"synapse-lie-bench")
          and proof["baseline_sha256"] == prior["control_sha256"] and proof["unchanged_images"] == 55,
          "build provenance")
    isa = read(build/"compare-isa.json")
    check(len(isa["pre"]) == 25 and len(isa["post"]) == 26 and
          isa["post"] == isa["pre"] | isa["fixture"] and
          all(isa["post"][k] == v for k, v in isa["pre"].items()), "control device code drift")
    data = measurements(scope, plan, matched, ORDER)
    check(data["comparison"]["both_faster"] == matched["both_faster"], "gate drift")
    return dict(**data, release=release, diagnostic_pairs=76)


def measurements(scope, plan, matched, order):
    root = scope/"remote"
    sibling = scope.resolve().parents[2]/"g01-halo-serving"
    original = sibling/"evidence/g01-halo-q2-combined-c8-8k-20261211-r1/remote"
    original_log = original/"q2-mtp-a.jsonl"
    ref = plan["references"]["dec11"]
    check(sha(original_log) == ref["log_sha256"] and
          sha(root/"tokens.json") == ref["sha256"] == plan["tokens_sha256"], "reference inputs")
    inputs = read(root/"tokens.json")
    reference = job_rows([json.loads(s) for s in original_log.read_text().splitlines()], inputs, ref["output"])
    check(matched == read(scope/"offline-matched-comparison.json"), "offline reviewer mismatch")
    results = {}
    seen = []
    for w in plan["work"][1:]:
        name, env = w["name"], w["env"]
        mode, _, arm = name.split("-")
        seen.append(arm)
        check(env["LIE_DIAG_QWEN_GDN_PAIR"] == str(int(not arm.startswith("off")))
              and env["LIE_DIAG_QWEN_BATCH_WITNESS"] == str(int(arm == "witness")), "wrong switch")
        status = read(root/(name+"-exit.json"))
        records = [json.loads(s) for s in (root/(name+".jsonl")).read_text().splitlines()]
        header = records[0]
        check(header["build_id"] == SOURCE and header["context_capacity"] == 16384
              and header["mode"] == mode and header["cache_policy"] == "off"
              and not header["live_session_cache"] and header["rope_scaling"] == "native"
              and records[-1]["event"] == "complete" and records[-1]["exit_code"] == 0, "wrong protocol")
        counts = job_rows(records, inputs, ref["output"])
        check(counts == (reference if mode == "mtp" else [(0, 0)]*8), "per-user draft drift")
        sample, = (r for r in records if r["event"] == "sample")
        counters = prefill_dispatch(sample)
        check(sample["users"] == 8 and sample["output_tokens"] == 1024 and sample["warmup"] == 0
              and sample["cache_hits"] == sample["ssd_hits"] == 0, "cache or sample drift")
        lines = (root/(name+".stderr")).read_text().splitlines()
        review = matched["results"][name]
        calls = sample["decode_batches"] + sample["decode_single_calls"]
        check(calls == review["calls"] == (99 if mode == "mtp" else 135)
              and sum(d for d, _ in counts) == review["offered"] == (686 if mode == "mtp" else 0)
              and sum(a for _, a in counts) == review["accepted"] == (330 if mode == "mtp" else 0),
              "call or speculation count drift")
        if arm == "witness":
            check(witness(lines) == review["paired"], "dispatch mismatch")
            continue
        check(not any("LIE_QWEN_GDN_PAIR " in s or "_BATCH_WITNESS " in s for s in lines),
              "instrumented timing")
        diag = sample["diagnostics"]
        pp, tg = 65536e9/diag["prefill_ns"], 1024e9/diag["decode_ns"]
        check(diag["valid"] and review["exact"] and pp == review["pp"] and tg == review["tg"]
              and diag["prefill_ns"] == review["prefill_ns"] and diag["decode_ns"] == review["decode_ns"]
              and sample["wall_ns"] == review.get("wall_ns", sample["wall_ns"]),
              "incorrect phase denominator")
        results[arm] = dict(prefill_ns=diag["prefill_ns"], decode_ns=diag["decode_ns"],
                            wall_ns=sample["wall_ns"], pp=pp, tg=tg, peak_cpu_mc=status["peak_cpu_mc"])
    check(tuple(seen) == order, "wrong order")
    data = dict(source=SOURCE, results=results, comparison=compare(results),
                per_user_draft_accepted=reference, physical_input_sha256=ref["sha256"],
                historical_log_sha256=ref["log_sha256"])
    if order == REVERSE_ORDER:
        data["confirmed_prefill_per_sample"] = counters
    return data


def duration_checks(results):
    """Only the first three controls set the noise allowance for each clock."""
    checks = {}
    for field in ("prefill_ns", "decode_ns", "wall_ns"):
        samples = [results[name][field] for name in REVERSE_ORDER[:-1]]
        check(all(type(t) is int and t > 0 for t in samples), "invalid duration")
        controls = samples[:3]
        span = max(controls)/min(controls)-1
        b1, a1, a2, b2 = samples[3:]
        delta = (b1+b2)/(a1+a2)-1
        passed = delta <= span
        if field == "decode_ns":
            passed = b1 < a1 and b2 < a2 and delta < -span
        checks[field] = dict(span=span, delta=delta, passed=passed)
    return checks


def reverse_report(base):
    prior = report(base)
    first = read(base/"g01-unified-gdn-c8-20261213-r1/plan.json")
    scope = base/"g01-unified-gdn-c8-reverse-20261213-r1"
    plan, release, matched = sealed(scope, REVERSE_PLAN, prior["release"])
    check(all(first[k] == plan[k] for k in ("build_proof", "benchmark", "references",
              "tokens_sha256", "model_assets", "cpu_limit_mc")), "comparison protocol drift")
    check(prior["release"]["binary_sha256"] == release["binary_sha256"], "binary drift")
    commands = {w["name"]: w for w in first["work"]}
    for w in plan["work"]:
        name = w["name"]
        origin = "mtp-dec11-off1" if name.endswith(REVERSE_ORDER[:3]) else name
        original = json.dumps(commands[origin]).replace(first["label"], plan["label"])
        check(json.loads(original.replace(origin, name)) == w, "argv or environment drift")
    data = measurements(scope, plan, matched, REVERSE_ORDER)
    checks = duration_checks(data["results"])
    passed = all(row["passed"] for row in checks.values())
    check(checks == matched["checks"] and passed == matched["passed"], "reverse gate drift")
    return dict(**data, release=release, order=REVERSE_ORDER, checks=checks, passed=passed,
                previous_plan=PLAN, previous_release=prior["release"]["release_sha256"])


def rows(data):
    for arm, row in data["results"].items():
        yield (f'| {arm} | {row["prefill_ns"]/1e9:.3f} | {row["decode_ns"]/1e9:.3f} | '
               f'{row["pp"]:.2f} | {row["tg"]:.2f} | {row["wall_ns"]/1e9:.3f} |')


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("base", type=Path)
    cli.add_argument("--check-table", type=Path)
    cli.add_argument("--reverse", action="store_true", help="Replay the independent controls and BAAB window")
    args = cli.parse_args()
    data = (reverse_report if args.reverse else report)(args.base)
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in rows(data):
            check(lines.count(row) == 1, "wrong or missing GDN comparison " + row)
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
