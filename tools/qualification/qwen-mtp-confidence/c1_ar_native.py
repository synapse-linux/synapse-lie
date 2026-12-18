#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reproduce the native short C1 comparison, including the first request."""
import json
from pathlib import Path
import sys
import tempfile

from c1_ar_steady import ARMS, summarize
from c1_attention import release
from report import check, read, sha
from serving_images import extract, sections, signature


PLAN = "6d21b0cec15ea79398ba3a9e411fb5e41a70060e5023f1801cf3a9d417ca5487"
REFERENCE = "07f158bd2613efab7c3dfaf0f1d0aaf9aaf8d1819acb513a710a7a17cb2e3f9b"


def compare_images(reference, native):
    check(sha(reference) == REFERENCE, "wrong relinked reference")
    with tempfile.TemporaryDirectory() as tmp:
        left, right = [extract(path, Path(tmp) / str(i))
                       for i, path in enumerate((reference, native))]
        check(len(left) == len(right) == 47, "unexpected HIP object count")
        entries = 0
        for a, b in zip(left, right, strict=True):
            check(sections(a) == sections(b), "GPU .text or .rodata changed")
            before = sorted(signature(a))
            check(before == sorted(signature(b)), "GPU entry changed")
            entries += len(before)
        check(entries == 1381, "unexpected HIP entry count")
        return dict(objects=len(left), entries=entries, reference_sha256=REFERENCE)


def verify_dispatch(dispatch):
    check(dispatch["supported"] and dispatch["exact"] and not dispatch["pending"]
          and not dispatch["overflowed"] and dispatch["confirmed_batches"] == 1
          and dispatch["unconfirmed_batches"] == 0, "missing scalar dispatch")
    counts = dispatch["confirmed"]
    check({k: v for k, v in counts.items() if v} == dict(scalar_dense=12, attention_rows=24576),
          "unexpected attention family or work")


def validated_jobs(events, mode, tokens, expected, counts, *, warmups, repetitions):
    """Check cold C1 jobs independently of the aggregation for each experiment."""
    identity = events[0]
    required = dict(event="identity", suite="core", mode=mode, context_capacity=4096,
                    prefill_chunk=2048, output_limit=128, users=1, warmups=warmups, repetitions=repetitions,
                    cache_policy="off", prefix_cache_bytes=0, live_session_cache=False,
                    eos_policy="ignore", synthetic=False)
    check(all(identity[k] == v for k, v in required.items()) and
          events[-1]["event"] == "complete" and events[-1]["exit_code"] == 0,
          "wrong protocol or incomplete process")
    check(len(tokens) == 2048 and len(expected) == 128 and
          [r["physical_ids"] for r in events if r["event"] == "input"] == [tokens],
          "physical token mismatch")
    jobs = [r for r in events if r["event"] == "job"]
    samples = [r for r in events if r["event"] == "sample"]
    check(len(jobs) == len(samples) == warmups + repetitions, "incomplete sample series")
    for record in samples:
        verify_dispatch(record["prefill_attention_dispatch"])
    for i, job in enumerate(jobs):
        check(job["warmup"] == (i < warmups) and job["rep"] == i and job["finish"] == "length"
              and job["prefill_calls"] == 1 and job["prefill_tokens"] == job["prompt_tokens"] == 2048
              and job["output_tokens"] == 128 and job["output_ids"] == expected
              and job["prefill_scope"] == jobs[0]["prefill_scope"], "unexpected output or timer")
        check(job["cached_tokens"] == job["live_cached_tokens"] == job["ssd_cached_tokens"]
              == job["checkpoint_replayed_tokens"] == 0, "state reuse")
        check([job[k] for k in ("mtp_drafted_tokens", "mtp_accepted_tokens", "decode_calls")]
              == counts, "decode work changed")
    return jobs


def measure(events, mode, tokens, expected, counts, *, capture=False):
    warmups, repetitions = (0, 1) if capture else (1, 3)
    jobs = validated_jobs(events, mode, tokens, expected, counts,
                          warmups=warmups, repetitions=repetitions)
    if capture:
        return None  # The diagnostic reads the entire state inside the prefill timer.
    rates = summarize([[r["prefill_ns"], r["decode_ns"]] for r in jobs])
    return dict(rates, counts=counts, scope=jobs[0]["prefill_scope"])


def common_dense(plan, mtp, *, jobs=4):
    """Only compare host entries actually covered by the qwen-dense ledger."""
    check(plan["supported"] and plan["host_dispatch_observed"]
          and plan["provider"] == "qwen-dense" and plan["abi"] == 2, "wrong ledger")
    entries = [e for e in plan["entries"] if e["phase"] == "prefill"]
    draft = [e for e in entries if e["name"].startswith("mtp.")]
    expected = ["mtp.embedding", "mtp.head.down", "mtp.head.up", "mtp.hidden"] if mtp else []
    check(sorted(e["name"] for e in draft) == expected
          and all(e["dispatch_count"] == 0 and int(e["observed_route_mask"], 16) == 0
                  for e in draft), "predictor dispatched during prefill")
    core = [e for e in entries if e not in draft]
    check(len(core) == len({e["name"] for e in core}) == 20
          and all(e["fallback_reason"] == 0 for e in core)
          and jobs > 0 and sum(e["dispatch_count"] for e in core) == 174 * jobs, "dense prefill coverage")
    return sorted(core, key=lambda e: e["name"])


def between(polls, before_size, published_size, job, *, bound_first=False):
    """Use only whole poll brackets inside submission to first emitted token.

    The previous sample (or readiness) must precede submission. The job
    record is written after TURN_END. Bound both ends with CLOCK_MONOTONIC
    and the measured admission-to-end interval. Counters precede the stat
    inside each poll, so allow one more poll past publication for the upper
    bound. The final poll observes an already exited, unreaped child.
    """
    check(0 < before_size < published_size and 0 < job["first_token_ns"] <= job["total_ns"],
          "invalid submission bounds")
    left = max(i for i, p in enumerate(polls) if p[1] < before_size)
    right = next(i for i, p in enumerate(polls) if p[1] >= published_size)
    earliest = polls[left][6]
    latest = polls[right][7] - job["total_ns"]
    check(earliest <= latest, "inconsistent publication clocks")
    inside = [p for p in polls if latest <= p[6] and p[7] <= earliest + job["first_token_ns"]]
    check(all(type(p[5]) is int and p[5] > 0 for p in inside), "invalid frequency counter")
    lower = inside[-1][2] - inside[0][2] if inside else 0
    upper = polls[min(right+1, len(polls)-1)][2] - polls[left][2]
    check(0 <= lower <= upper, "inconsistent byte bounds")
    bounds = {}
    if bound_first:
        # The first poll wholly after the latest possible first token
        # encloses all earlier reads, even if it includes some decode.
        end = next((p for p in polls if p[6] >= latest + job["first_token_ns"]), None)
        ceiling = min(upper, end[2] - polls[left][2]) if end else upper
        check(lower <= ceiling, "inconsistent pre-token byte bounds")
        bounds["pre_token_read_ceiling"] = ceiling
    return dict(**bounds, pre_token_freq_hz=[p[5] for p in inside], pre_token_read_floor=lower,
                turn_read_ceiling=upper, start_uncertainty_ns=latest-earliest)


def telemetry(remote, name, *, jobs=4, bound_first=False):
    lines = (remote / (name + ".jsonl")).read_bytes().splitlines(keepends=True)
    records = list(map(json.loads, lines))
    check([r["event"] for r in records] == ["identity", "core_ready", "input"] +
          ["job", "sample"] * jobs + ["kernel_dispatch", "complete"], "unexpected event order")
    status = read(remote / (name + "-exit.json"))
    polls = status["io_samples"] + [status["final_io"]]
    check(all(p and len(p) == 8 and p[6] <= p[7] for p in polls)
          and all(a[7] <= b[6] and a[1] <= b[1] and a[2] <= b[2] for a, b in zip(polls, polls[1:]))
          and polls[-1][1] == sum(map(len, lines)), "incomplete poll history")
    return [between(polls, sum(map(len, lines[:2 if i == 3 else i])),
                    sum(map(len, lines[:i+1])), records[i], bound_first=bound_first)
            for i in range(3, 3 + jobs * 2, 2)]


def report(scope):
    plan, review, record = release(scope, PLAN)
    remote = scope / "remote"
    tokens = read(remote / "tokens.json")
    proof = read(scope / "proof.json")
    check(sha(scope / "proof.json") == plan["build_receipt_sha256"]
          and proof["signature"] == sha(scope / "image.json")
          and proof["binary_sha256"] == sha(remote / "bench"), "native receipt mismatch")
    reference = scope.with_name("g01-ar-key-lookahead-20261217-r1") / "remote" / "bench"
    images = compare_images(reference, remote / "bench")
    results, counters, observations = {}, [], {}
    order = ["preflight-bench"]
    for model, arms in (("q4", ARMS), ("q2", reversed(ARMS))):
        for arm in arms:
            mode = "mtp" if arm == "native" else "ar"
            name = f"timing-{model}-{mode}-{arm}-a"
            cmd = read(remote / (name + "-command.json"))
            env = dict(PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib")
            if arm == "trial":
                env["LIE_DIAG_F32_AR_KEY_PREFETCH"] = "1"
            check(cmd["env"] == env and ("--mtp" in cmd["argv"]) == (mode == "mtp"), name)
            events = list(map(json.loads, (remote / (name + ".jsonl")).read_bytes().splitlines()))
            check(events[0]["build_id"] == plan["assets"]["bench"]["identity"]["build_id"], name)
            ledger, = [r["kernel_plan"] for r in events if r["event"] == "kernel_dispatch"]
            counters.append(common_dense(ledger, mode == "mtp"))
            observations[name] = telemetry(remote, name)
            results[name] = measure(events, mode, tokens, plan["archived_outputs"][model],
                                    plan["expected_counts"][model + "-" + mode])
            order.append(name)
    check(order == [s["name"] for s in plan["work"]] and results == review["runs"]
          and len({r["scope"] for r in results.values()}) == 1, "order, timer or reviewer mismatch")
    check(all(rows == counters[0] for rows in counters), "dense prefill routes changed")
    return dict(window=record, source=proof["source"], bench_sha256=proof["binary_sha256"],
                observed_dense_prefill=counters[0], pre_token_polls=observations,
                tokens_sha256=plan["tokens_sha256"], device_comparison=images,
                criterion=plan["qualification"]["criterion"], process_order=order[1:], runs=results)


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, sort_keys=True))
