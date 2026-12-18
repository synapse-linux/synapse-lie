#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Warm-process C1 diagnostic. The statistical unit is a process, not a token."""
from pathlib import Path
import json
from statistics import median
import sys

from c1_attention import release
from report import check, read, sha

PLAN = "f6bd4b0f213cd74f80398144432917b32d5d78c74f3707d54902d0cfc3697ea9"
ARMS = ("base", "trial", "native")


def compare(samples):
    check(set(samples) == set(ARMS) and all(len(rows) == 2 for rows in samples.values()),
          "expected ABM then MBA")
    delta = {phase: [100 * (y[phase] / x[phase] - 1)
                     for x, y in zip(samples["base"], samples["trial"])]
             for phase in ("pp", "tg")}
    medians = {arm: {k: median(r[k] for r in rows) for k in ("pp", "tg")}
               for arm, rows in samples.items()}
    passed = min(delta["pp"]) > 0 and min(delta["tg"]) >= -1 and median(delta["tg"]) >= -0.5
    return dict(paired_pct=delta, medians=medians, passed=passed, processes=samples)


def summarize(times):
    check(len(times) == 4 and all(pp > 0 and tg > 0 for pp, tg in times), "missing timing")
    return dict(pp=median(2048e9 / a for a, _ in times[1:]),
                tg=median(128e9 / b for _, b in times[1:]), ns=times)


def report(scope):
    plan, review, record = release(scope, PLAN)
    remote = scope / "remote"
    tokens = read(remote / "tokens.json")
    proof = read(scope / "proof.json")
    check(sha(scope / "proof.json") == plan["build_receipt_sha256"]
          and proof["wrapper"] == sha(Path(__file__).with_name("c1_ar_lookahead.c")),
          "missing host witness")
    order, results, scopes = ["preflight-bench"], {}, set()
    for model in ("q4", "q2"):
        samples = {arm: [] for arm in ARMS}
        for suffix, arms in (("a", ARMS), ("b", reversed(ARMS))):
            for arm in arms:
                mode = "mtp" if arm == "native" else "ar"
                name = f"timing-{model}-{mode}-{arm}-{suffix}"
                order.append(name)
                events = [json.loads(s) for s in (remote / (name + ".jsonl")).read_bytes().splitlines()]
                jobs = [e for e in events if e["event"] == "job"]
                check(events[0]["suite"] == "core" and events[0]["mode"] == mode and
                      events[0]["cache_policy"] == "off" and not events[0]["live_session_cache"] and
                      events[-1]["event"] == "complete" and events[-1]["exit_code"] == 0 and
                      [e["physical_ids"] for e in events if e["event"] == "input"] == [tokens], name)
                counters = plan["expected_counts"][model + "-" + mode]
                for i, job in enumerate(jobs):
                    scopes.add(job["prefill_scope"])
                    check(job["rep"] == i and job["warmup"] == (i == 0) and
                          job["prefill_calls"] == 1 and job["prefill_tokens"] == 2048 and
                          job["output_ids"] == plan["archived_outputs"][model] and
                          job["cached_tokens"] == job["checkpoint_replayed_tokens"] == 0 and
                          [job[k] for k in ("mtp_drafted_tokens", "mtp_accepted_tokens",
                                           "decode_calls")] == counters, name)
                marks = [line for line in (remote / (name + ".stderr")).read_text().splitlines()
                         if line.startswith("G01_SCATTER")]
                check(marks == ["G01_SCATTER " + " ".join(str(i if a == arm else 0) for a in ARMS)
                                for i in range(12, 49)], "submitted leaf")
                rates = summarize([[j["prefill_ns"], j["decode_ns"]] for j in jobs])
                check(dict(rates, counts=counters, scope=jobs[0]["prefill_scope"])
                      == review["runs"][name], "online and offline results differ")
                samples[arm].append(rates)
        results[model] = compare(samples)
    check(order == [s["name"] for s in plan["work"]] and len(scopes) == 1, "order or timer")
    return dict(window=record, models=results, prefill_scope=scopes.pop(), counts=plan["expected_counts"],
                bench_sha256=proof["binary_sha256"], tokens_sha256=plan["tokens_sha256"],
                criterion=plan["qualification"]["criterion"], process_order=order[1:])


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, sort_keys=True))
