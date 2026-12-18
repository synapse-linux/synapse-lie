#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay first-block attention dispatches at the published Halo allocation."""
import argparse
import csv
import json
from pathlib import Path
from statistics import median

from c1_attention import leaf, matched, release
from c1_integrated import read_arm, verify_order
from c1_release import FIRST, WALK, inventory, pressure
from c1_scatter import FIXTURES, LEAVES, ORDERS, PLAN as SHORT, SYMBOLS
from report import check, read, sha


PLAN = "6af0faa81d9d3c20073a3377a858babfd83aafa148e609a96b99b708c0b9b214"
SOURCE = "ceb75776f77c1b9f25ee0382866c76f0eef39e95"
ARMS = ("control", "quad")
TRIPLE = {"ar": "AttentionScalarHeadTriple", "mtp": "AttentionScalarHeadTripleDenseFinalized"}
SWITCH = "LIE_DIAG_F32_LONG_QUAD"


def geometry(rows, width):
    """Allow only the twelve attested attention grids to change width."""
    check(width in (1536, 2048), "unknown grid")
    result = []
    for symbol, shape in rows:
        if symbol == "attention":
            check(shape == (width, 2048, 1, 256, 1, 1), "unexpected attention shape")
            shape = shape[1:]
        result.append((symbol, shape))
    check(sum(name == "attention" for name, _ in result) == 12, "wrong attention count")
    return result


def first_jobs(archive, plan, tokens):
    counts = {}
    for label in ORDERS:
        model = label.split("-")[0]
        with (archive / "remote" / (label+"-new-a.jsonl")).open() as stream:
            job = next(row for row in map(json.loads, stream) if row["event"] == "job")
        check(job["prompt_tokens"] == job["prefill_tokens"] == len(tokens) == 2048
              and job["output_tokens"] == 128 and job["output_ids"] == plan["archived_outputs"][model],
              "incompatible archived output")
        counts[label] = [job[k] for k in ("mtp_drafted_tokens", "mtp_accepted_tokens", "decode_calls")]
    check(counts == plan["expected_counts"], "wrong speculation reference")
    return counts


def decode_accounting(job, service):
    elapsed = service["duration_ns"]
    check(service["scope"] == "completed_executor_calls"
          and service["calls"] == job["decode_calls"]
          and service["tokens"] == job["output_tokens"] == 128
          and 0 < elapsed == job["decode_ns"] <= job["checkpoint_decode_ns"], "decode accounting")
    return dict(executor_ns=elapsed, outside_calls_ns=job["checkpoint_decode_ns"] - elapsed)


def decode_trace(path):
    """Only the suffix of the one-token witness, never the TG128 run."""
    with path.open(newline="") as stream:
        rows = sorted(csv.DictReader(stream), key=lambda r: int(r["Start_Timestamp"]))
    start = next(i for i, row in enumerate(rows)
                 if "::EmbedKernel(" in row["Kernel_Name"] and int(row["Grid_Size_X"]) == 256)
    return [(r["Kernel_Name"], *(int(r[k+"_"+axis]) for k in ("Grid_Size", "Workgroup_Size")
                                for axis in "XYZ")) for r in rows[start:]]


def compare(remote, label, tokens, plan, previous, counts, reviewed):
    ref, = (w for w in previous["work"] if w["name"] == label+"-new-a")
    return compare_cell(remote, label, tokens, plan, ref, counts, reviewed, SOURCE)


def arm_env(base, arm, *, automatic=False):
    check(arm in ARMS and SWITCH not in base, "contaminated attention control")
    if automatic:
        return {**base, SWITCH: "0"} if arm == "control" else base
    return base if arm == "control" else {**base, SWITCH: "1"}


def compare_cell(remote, label, tokens, plan, ref, counts, reviewed, source, *, automatic=False):
    verify_order(label, plan["work"], ORDERS, arms=ARMS)
    model, mode = label.split("-")
    times, grids, jobs, names, observations, suffixes = {}, {}, {}, {}, {}, {}
    for arm, width in zip(ARMS, (2048, 1536), strict=True):
        symbol = TRIPLE[mode] if arm == "control" else LEAVES[mode][1]
        env = arm_env(ref["env"], arm, automatic=automatic)
        jobs[arm], path = read_arm(remote, label, tokens, plan, source, arm, "abcd", env,
                                   counts=counts, release_geometry=True)
        excluded = (SYMBOLS | set(TRIPLE.values())) - {symbol}
        duration, dispatches = leaf(path, symbol, excluded, grid_x=width)
        witness = reviewed["arms"][arm]
        check(witness["kernel"] == symbol and witness["device_attention_ns"] == duration
              and witness["trace_sha256"] == sha(path), "trace review disagreement")
        grids[arm] = geometry(dispatches, width)
        suffixes[arm] = decode_trace(path)
        times[arm], names[arm] = duration, symbol
        observations[arm] = []
        for sample, job in zip("abcd", jobs[arm], strict=True):
            name = f"timing-{label}-{arm}-{sample}"
            with (remote / (name+".jsonl")).open() as stream:
                service, = (r["decode_service"] for r in map(json.loads, stream) if r["event"] == "sample")
            observations[arm].append(dict(**pressure(read(remote / (name+"-exit.json"))),
                                          **decode_accounting(job, service)))
    check(grids["control"] == grids["quad"], "other prefill dispatches differ")
    check(suffixes["control"] == suffixes["quad"], "one-token trace suffix differs")
    gate = plan["qualification"]
    result = matched(jobs["control"], jobs["quad"], plan["archived_outputs"][model], gate, mode)
    gain = 100 * (1 - times["quad"]/times["control"])
    passed = result["timing_pass"] and gain >= gate["device_gain_pct"]
    check(passed == reviewed["passes"] and gain == reviewed["device_gain_percent"]
          and reviewed["exact_ids_and_mtp"], "gate disagreement")
    for phase in ("pp", "tg"):
        rates = result[phase]
        rates["quad"] = rates.pop("candidate")
        check(all(rates[arm] == reviewed["arms"][arm][phase] for arm in ARMS)
              and rates["paired_pct"] == reviewed[phase+"_pairs_percent"], "rate disagreement")
    return dict(**result, attention_ns=times, kernels=names, prefill_dispatches=len(grids["quad"]),
                matched_trace_suffix=len(suffixes["control"]), device_gain_pct=gain,
                counts=counts[label], order=ORDERS[label],
                observations=observations, passed=passed)


def report(scope, build, baseline, archive):
    previous, ref = inventory(baseline, FIRST)
    old, long_ref = inventory(archive, WALK)
    plan, review, record = release(scope, PLAN, read(baseline/"post-release.json"))
    remote = scope/"remote"
    proof = read(build/"proof.json")
    binary = plan["assets"]["bench"]
    check(sha(build/"proof.json") == plan["isa_receipt_sha256"]
          and proof["build"] == SOURCE == binary["identity"]["build_id"]
          and proof["binaries"]["bench"]["sha256"] == binary["sha256"]
          and proof["prior"] == previous["assets"]["candidate"]["sha256"]
          and proof["audit"]["identical_allocated"][".text"] == 47, "build mismatch")
    check(plan["reference_plan_sha256"] == FIRST and plan["source_plan"] == SHORT
          and plan["fixture_plans"] == FIXTURES and previous["previous_walk"] == WALK
          and plan["model_assets"] == previous["model_assets"] == old["model_assets"]
          and len(plan["work"]) == 41 and read(remote/"preflight-bench.stdout") == binary["identity"]
          and sha(scope/"offline-review.json") == sha(remote/"review.stdout"), "scope drift")
    tokens = read(remote/"tokens.json")
    check(tokens == read(archive/"remote/tokens.json")[:2048] == read(baseline/"remote/tokens.json")[:2048],
          "changed prompt")
    counts = first_jobs(archive, plan, tokens)
    states = [read(remote/(w["name"]+"-exit.json")) for w in plan["work"]]
    peak = max(row["peak_cpu_mc"] for row in states)
    check(peak <= plan["cpu_limit_mc"], "thermal limit")
    results = {label: compare(remote, label, tokens, plan, previous, counts, review["workloads"][label])
               for label in ORDERS}
    passed = all(cell["passed"] for cell in results.values())
    check(passed == review["qualified"], "joint decision")
    return dict(window=record, build=SOURCE, binary=binary["sha256"], peak_cpu_mc=peak,
                reference=ref, archive=long_ref, tokens_sha256=plan["tokens_sha256"],
                gate=plan["qualification"], results=results, passed=passed)


def table(data):
    for label in ORDERS:
        r = data["results"][label]
        cells = [label.upper(), f'{r["device_gain_pct"]:+.2f}%']
        for k in ("pp", "tg"):
            cells.extend([f'{median(r[k]["control"]):.2f} → {median(r[k]["quad"]):.2f}',
                          f'{r[k]["median_pct"]:+.3f}%'])
        cells += [str(sum(v > 0 for v in r["pp"]["paired_pct"])) + "/4",
                  f'{min(r["tg"]["paired_pct"]):+.3f}%', "Pass" if r["passed"] else "Fail"]
        yield "| " + " | ".join(cells) + " |"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("scope", "build", "baseline", "archive"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--check-table", type=Path)
    args = parser.parse_args()
    data = report(args.scope, args.build, args.baseline, args.archive)
    if args.check_table:
        lines = args.check_table.read_text().splitlines()
        for line in table(data):
            check(lines.count(line) == 1, "stale or duplicate row " + line)
    print(json.dumps(data, sort_keys=True, indent=2, allow_nan=False))
