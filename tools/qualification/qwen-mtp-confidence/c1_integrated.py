#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the unified Q2 short MTP candidate and the AR and Q4 holdouts."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median

from c1_attention import (CANDIDATE, CONTROL, SHARED, SWITCH, leaf, matched,
                          release, workload)
from c1_order import REVERSE
from c1_ple import PLAN as OBSERVER
from report import check, read, sha

PLAN = "4d2c7ceb91dcbcc2e468dea725203960d7662ad2e4640f3e3b633681102450b7"
SOURCE = "592bcad5d43b4c125b1d278badbbd64c223dd711"
DENSE = "AttentionScalarHeadQuadDenseDpp"
ORDERS = {"q2-mtp": "ABBABAAB", "q4-mtp": "BAAB", "q2-ar": "ABBA", "q4-ar": "BAAB"}
COUNTS = {"q2-mtp": [78, 57, 71], "q4-mtp": [89, 67, 61],
          "q2-ar": [0, 0, 128], "q4-ar": [0, 0, 128]}
ARMS = ("control", "default")


def selection(label, arm):
    check(label in ORDERS and arm in ARMS, "unknown C1 route")
    env = {} if arm == "default" else {SWITCH: "0" if label == "q2-mtp" else "1"}
    if label.endswith("-ar"):
        return DENSE, env
    return (CANDIDATE if label == "q2-mtp" and arm == "default" else CONTROL), env


def verify_order(label, work, orders=ORDERS, *, arms=ARMS):
    prefix = f"timing-{label}-"
    actual = [step["name"][len(prefix):] for step in work if step["name"].startswith(prefix)]
    expected = [arms[ch == "B"] + "-" + "abcd"[i//2] for i, ch in enumerate(orders[label])]
    check(actual == expected, "wrong timing order " + label)


def holdout(jobs, gate, pp_limit):
    # The override must be inert. There is no speedup target on these arms.
    result = {}
    for short, key, tokens in (("pp", "checkpoint_prefill_ns", 2048), ("tg", "checkpoint_decode_ns", 128)):
        for arm in ARMS:
            check(len(jobs[arm]) == 2 and all(isfinite(row[key]) and row[key] > 0 for row in jobs[arm]),
                  "missing or invalid holdout pair")
        a, b = [[tokens * 1e9 / row[key] for row in jobs[arm]] for arm in ARMS]
        pairs = [100 * (y/x-1) for x, y in zip(a, b, strict=True)]
        result[short] = dict(control=a, candidate=b, paired_pct=pairs, median_pct=median(pairs))
    result["timing_pass"] = (min(result["tg"]["paired_pct"]) >= -gate["max_tg_loss_pct"]
                             and result["pp"]["median_pct"] >= -pp_limit)
    return result


def read_arm(remote, label, tokens, plan, source, arm, samples, env, *, counts=COUNTS, release_geometry=False):
    """Check all invocations and the archived decode before comparing timings."""
    model, mode = label.split("-")
    reference = plan["archived_outputs"][model]
    check(len(reference) == 128 and plan["expected_counts"][label] == counts[label], "invalid reference")
    files = [f"timing-{label}-{arm}-{s}" for s in samples]
    trace = f"trace-{label}-{arm}"
    for name in files + [trace]:
        step, = [s for s in plan["work"] if s["name"] == name]
        cmd = read(remote / (name + "-command.json"))
        base = dict(PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib")
        check(step["env"] == env and cmd["env"] == {**base, **env}, "wrong overrides " + name)
        argv = cmd["argv"]
        check(("--mtp" in argv) == (mode == "mtp")
              and plan["assets"]["bench"]["path"] in argv
              and argv[argv.index("--model")+1] == plan["model_assets"]["qwen_" + model]["path"]
              and ("--kernel-trace" in argv) == (name == trace), "wrong invocation " + name)
        with (remote / (name + ".jsonl")).open() as stream:
            check(json.loads(stream.readline())["build_id"] == source, "unexpected build")
    jobs = [workload(remote, name, tokens, 128, mode, release_geometry=release_geometry) for name in files]
    for j in jobs:
        check(j["output_ids"] == reference and
              [j[k] for k in ("mtp_drafted_tokens", "mtp_accepted_tokens", "decode_calls")] == counts[label],
              "output or speculation drift " + label)
    witness = workload(remote, trace, tokens, 1, mode, release_geometry=release_geometry)
    check(witness["output_ids"] == reference[:1], "trace mismatch")
    csv_path = remote / (trace + "_kernel_trace.csv")
    return jobs, csv_path


def compare(root, label, tokens, plan, reviewed, *, orders=ORDERS, select=selection,
            source=SOURCE, symbols=frozenset((CONTROL, CANDIDATE, DENSE)), costs=None):
    model, mode = label.split("-")
    verify_order(label, plan["work"], orders)
    reference = plan["archived_outputs"][model]
    remote = root / "remote"
    jobs, duration, geometry, dispatch = {}, {}, {}, {}
    samples = "abcd" if len(orders[label]) == 8 else "ab"
    treatment = select(label, "control")[0] != select(label, "default")[0]
    check(not treatment or len(samples) == 4, "incomplete treatment")
    for arm in ARMS:
        symbol, env = select(label, arm)
        check(symbol in symbols, "unknown attention kernel")
        jobs[arm], csv_path = read_arm(remote, label, tokens, plan, source, arm, samples, env)
        duration[arm], geometry[arm] = leaf(csv_path, symbol, symbols - {symbol},
                                            costs=costs if arm == "default" else None)
        sealed = reviewed["arms"][arm]
        check(duration[arm] == sealed["device_attention_ns"] and symbol == sealed["kernel"] and
              sha(csv_path) == sealed["trace_sha256"], "device review mismatch")
        dispatch[arm] = symbol
    check(geometry["control"] == geometry["default"], "unmatched dispatch sequence " + label)
    gate = plan["qualification"]
    gain = 100 * (1 - duration["default"]/duration["control"])
    if treatment:
        result = matched(jobs["control"], jobs["default"], reference, gate, mode)
        passed = result["timing_pass"] and gain >= gate["device_gain_pct"]
    else:
        result = holdout(jobs, gate, plan["control_max_median_pp_loss_pct"])
        passed = result["timing_pass"]
    check(passed == reviewed["passes"] and reviewed["exact_ids_and_mtp"] and
          all(result[k]["paired_pct"] == reviewed[k + "_pairs_percent"] for k in ("pp", "tg")),
          "sealed rate mismatch")
    for key in ("pp", "tg"):
        result[key]["default"] = result[key].pop("candidate")
    return dict(**result, attention_ns=duration, launches=dispatch, device_gain_pct=gain,
                prefill_dispatches=len(geometry["default"]), counts=COUNTS[label],
                matched_timed_ids=2*len(samples)*128, order=orders[label], passed=passed)


def report(root):
    build = root.with_name("g01-unified-c1-q2-dpp-build-20261212-r1")
    baseline = root.with_name("g01-unified-c1-softmax-order-20261212-r1")
    probe = root.with_name("g01-unified-c1-softmax-ple-20261212-r1")
    ar = root.parents[2] / "g01-halo-serving/evidence/g01-halo-dense-dpp-head-sharing-ar-model2k-20261211-r1"
    ar_plan = read(ar / "plan.json")
    check(sha(ar / "plan.json") == SHARED, "wrong historical AR plan")
    previous, _, reference = release(baseline, REVERSE)
    observer, _, predecessor = release(probe, OBSERVER, reference)
    plan, review, record = release(root, PLAN, predecessor)
    check(plan["reference_plan_sha256"] == REVERSE and
          plan["qualification"] == previous["qualification"] and
          plan["control_max_median_pp_loss_pct"] == 2 and
          plan["archived_outputs"] == previous["archived_outputs"] == observer["archived_outputs"] and
          all(plan[k] == ar_plan[k] == previous[k] for k in ("model_assets", "tokens_sha256")),
          "comparison input or gate drift")
    proof = read(build / "integrated-isa.json")
    binary = plan["assets"]["bench"]
    image = proof["programs"]["synapse-lie-bench"]
    check(sha(build / "integrated-isa.json") == plan["isa_receipt_sha256"]
          and proof["commit"] == binary["identity"]["build_id"] == SOURCE
          and proof["matched_attention_functions"] == len(proof["functions_sha256"]) == 30
          and proof["source_diff_sha256"] == sha(build / "changes.diff") == plan["kernel_diff_sha256"]
          and proof["plan_source_sha256"] == plan["build_source_manifest_sha256"]
          and all(image[k] == binary[k] for k in ("identity", "bytes", "sha256")), "wrong binary")
    tokens = read(root / "remote/tokens.json")
    check(len(plan["work"]) == 29 and plan["work"][0]["name"] == "preflight-bench", "scope")
    result = {label: compare(root, label, tokens, plan, review["workloads"][label])
              for label in ORDERS}
    passed = all(cell["passed"] for cell in result.values())
    check(passed == review["qualified"], "joint decision")
    states = [read(root / "remote" / (step["name"] + "-exit.json")) for step in plan["work"][1:]]
    return dict(source=SOURCE, binary=binary["sha256"], window=record, gate=plan["qualification"],
                control_max_median_pp_loss_pct=plan["control_max_median_pp_loss_pct"],
                peak_cpu_mc=max(row["peak_cpu_mc"] for row in states),
                lowest_available_bytes=min(row["lowest_available_memory_bytes"] for row in states),
                matched_attention_functions=proof["matched_attention_functions"],
                shared_attention_image=proof["shared_attention_image"], tokens_sha256=plan["tokens_sha256"],
                results=result, passed=passed)


def rows(data):
    for name in ORDERS:
        cell = data["results"][name]
        def rates(phase):
            r = cell[phase]
            return f'{median(r["control"]):.2f} → {median(r["default"]):.2f} | {r["median_pct"]:+.3f}%'
        yield (f'| {name.upper()} | {rates("pp")} | {rates("tg")} | '
               f'{min(cell["tg"]["paired_pct"]):+.3f}% | {"Pass" if cell["passed"] else "Fail"} |')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    data = report(args.scope.resolve())
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for row in rows(data):
            check(lines.count(row) == 1, "stale or duplicate row " + row)
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
