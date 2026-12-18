#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Bound reads and sampled frequencies in both Q4 orders without dropping slow rows."""
import argparse
import json
from pathlib import Path
from statistics import median

import c1_prompt_only as first
from c1_ar_native import telemetry
from c1_attention import release
from report import check, read, sha

PLAN = "347a5ce104d0b7417e4211c29b3078f6b7351085ab0c64fde0da9f07bf056cb1"
RUN = "g01-q4-prompt-only-order-20261218-r1"
ORDER = ("ar", "mtp", "mtp", "ar")


def stats(samples):
    """Equal weight per process within an order. The first job is always a warmup."""
    check(len(samples) == 4 and [s["mode"] for s in samples] == list(ORDER),
          "Q4 process order")
    result = {}
    for mode in ("ar", "mtp"):
        groups = [s["jobs"] for s in samples if s["mode"] == mode]
        check(all(len(g) == 4 and [j["warmup"] for j in g] == [True, False, False, False]
                  for g in groups), "warmup or repetitions")
        result[mode] = {}
        for phase in ("pp", "tg"):
            per_process = [median(j[phase] for j in g[1:]) for g in groups]
            result[mode][phase] = dict(median=median(per_process), per_process=per_process,
                                       first=median(g[1][phase] for g in groups),
                                       later=median(j[phase] for g in groups for j in g[2:]))
    return result


def timings(remote, name, mode, jobs):
    samples = telemetry(remote, name, jobs=len(jobs), bound_first=True)
    out = []
    for j, t in zip(jobs, samples, strict=True):
        check(j["prefill_scope"] == "prepared_phase_elapsed" and
              min(j["prefill_ns"], j["decode_ns"]) > 0, "timer")
        freqs = t["pre_token_freq_hz"]
        out.append(dict(warmup=j["warmup"], pp=2048e9/j["prefill_ns"], tg=128e9/j["decode_ns"],
                        prefill_ns=j["prefill_ns"], decode_ns=j["decode_ns"],
                        pre_token_polls=len(freqs), median_mhz=median(freqs)/1e6 if freqs else None,
                        pre_token_read_floor=t["pre_token_read_floor"],
                        pre_token_read_ceiling=t["pre_token_read_ceiling"],
                        turn_read_ceiling=t["turn_read_ceiling"]))
    return dict(name=name, mode=mode, jobs=out)


def replay(remote, review, plan, model, order, reps):
    rows, ledgers = [], []
    for i, mode in enumerate(order, 1):
        name = f"timing-{model}-{mode}-auto-{i}"
        events = list(map(json.loads, (remote / (name + ".jsonl")).read_bytes().splitlines()))
        check(events[0]["build_id"] == first.BUILD and events[0]["rope_scaling"] == "native",
              "wrong executable or RoPE")
        jobs = first.validated_jobs(events, mode, read(remote / "tokens.json"),
                                    plan["archived_outputs"][model],
                                    plan["expected_counts"][model + "-" + mode],
                                    warmups=1, repetitions=reps)
        counters, = [e["kernel_plan"] for e in events if e["event"] == "kernel_dispatch"]
        ledgers.append(first.ledger(counters, mode, len(jobs)))
        row = timings(remote, name, mode, jobs)
        record = review["runs"][name]
        check(record["ns"] == [[j["prefill_ns"], j["decode_ns"]] for j in jobs]
              and all(record[k] == median(j[k] for j in row["jobs"][1:]) for k in ("pp", "tg")),
              "reviewer disagreement")
        rows.append(row)
    check(all(value == ledgers[0] for value in ledgers), "prompt route changed across modes")
    return rows, ledgers[0]


def report(evidence):
    result = first.report(evidence)
    base = evidence / first.RUN / "remote"
    old = read(base / "plan.json")
    for model, order in first.ORDERS.items():
        rows, routes = replay(base, read(base / "review.stdout"), old, model, order, 1)
        result[model]["processes"] = rows
        check(result[model]["panels"] == {"lie_hip_qwen_gdn_prefill_panel16": 36},
              "missing GDN observation")
        if model == "q4":
            previous = routes
    root = evidence / RUN
    plan, review, record = release(root, PLAN, result["window"])
    check(plan["source_plan"] == first.PLAN and sha(root / "window.py") == plan["runner_sha256"]
          and all(plan[k] == old[k] for k in ("tokens_sha256", "archived_outputs", "expected_counts",
                                              "model_assets", "storage", "build_receipt_sha256"))
          and plan["assets"]["bench"]["sha256"] == old["assets"]["bench"]["sha256"],
          "changed controls")
    check([x["name"] for x in plan["work"]] ==
          ["preflight-bench"] + [f"timing-q4-{m}-auto-{i}" for i, m in enumerate(ORDER, 1)],
          "wrong order")
    rows, routes = replay(root / "remote", review, plan, "q4", ORDER, 3)
    check(routes == previous, "different Q4 prefill selection across orders")
    result["repeat"] = dict(window=record, processes=rows, summary=stats(rows))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(report(parser.parse_args().evidence), indent=2, sort_keys=True, allow_nan=False))
