#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check matched original-model synapse-lie-bench JSONL receipts offline."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

from model_walk_rates import CASES, summarize


def require(condition, message):
    if not condition:
        raise ValueError(message)


COMMON = ("schema", "execution", "suite", "mode", "users", "context_capacity",
          "prefill_chunk", "prefill_capacity", "rope_scaling", "generation",
          "eos_policy", "output_limit", "warmups", "repetitions", "input_kind",
          "cache_policy", "live_session_cache", "prefix_cache_bytes",
          "ssd_quota_bytes", "steering", "loop_detection", "loop_max_period",
          "loop_min_repeats", "loop_min_tokens", "reasoning_mode",
          "reasoning_effort", "mtp_model", "mtp_draft_tokens_requested")


def read(path, suite, mode, *, seed=None, ram_restore=False):
    inputs, jobs, points, samples = [], [], [], []
    with path.open(encoding="utf-8") as records:
        identity = json.loads(next(records, "{}"))
        require(identity.get("event") == "identity" and identity.get("synthetic") is False,
                "Expected original-model benchmark identity")
        config = {key: identity[key] for key in COMMON}
        generation = config["generation"]
        sampler_matches = (generation["temperature"] == 0 if seed is None else
                           generation["temperature"] > 0 and generation["seed"] == seed)
        if ram_restore:
            cache_matches = (config["cache_policy"] == "ram" and
                             identity["cache_budget_mode"] == "auto" and
                             config["prefix_cache_bytes"] is None)
        else:
            cache_matches = config["cache_policy"] == "off" and not config["prefix_cache_bytes"]
        require(config["suite"] == suite and config["mode"] == mode and
                config["schema"] == "synapse-lie.core-bench.v1" and
                config["execution"] == "shared-reactive-core" and
                config["input_kind"] == "physical-tokens" and
                config["eos_policy"] == "ignore" and config["output_limit"] == 128 and
                config["prefill_chunk"] == 2048 and
                sampler_matches and config["warmups"] == 0 and cache_matches and
                not config["live_session_cache"] and not config["ssd_quota_bytes"],
                "Unexpected benchmark geometry or policy")
        event = None
        for line in records:
            row = json.loads(line)
            require(event != "complete", "Records after benchmark completion")
            event = row["event"]
            if event == "input":
                tokens = row["physical_ids"]
                require(tokens and all(type(i) is int and i >= 0 for i in tokens),
                        "Invalid input token IDs")
                digest = hashlib.sha256(json.dumps(tokens, separators=(",", ":")).encode())
                inputs.append((len(tokens), digest.hexdigest()))
            elif event == "job":
                tokens = row["output_ids"]
                require(row["output_tokens"] == len(tokens) == 128 and
                        all(type(i) is int and i >= 0 for i in tokens) and not row["warmup"],
                        "Incomplete or invalid output token witness")
                jobs.append(row)
            elif event == "walk_point":
                points.append(row)
            elif event == "sample":
                samples.append(row)
            elif event == "complete":
                require(row.get("exit_code") == 0, "Benchmark did not complete successfully")
            elif event == "failed":
                raise ValueError("Benchmark reported failure")
    require(event == "complete", "Missing benchmark completion")
    return config, identity, inputs, jobs, points, samples


def first_difference(reference, candidate):
    return next(({"token": i, "reference_id": expected, "candidate_id": observed}
                 for i, (expected, observed) in enumerate(zip(reference, candidate, strict=True), 1)
                 if expected != observed), None)


def cohort(path, mode, prompt_tokens, *, seed=None, ram_restore=False):
    config, _, inputs, jobs, _, samples = read(path, "core", mode, seed=seed,
                                               ram_restore=ram_restore)
    users, reps = config["users"], config["repetitions"]
    require(users in (2, 4, 8) and type(reps) is int and reps > 0 and
            len(samples) == reps and [n for n, _ in inputs] == [prompt_tokens],
            f"Expected complete cohorts at {prompt_tokens} physical tokens")
    for rep, sample in enumerate(samples):
        require(sample["rep"] == rep and sample["users"] == users and
                sample["output_tokens"] == users * 128 and not sample["warmup"] and
                sample["ssd_hits"] == 0 and (ram_restore or sample["cache_hits"] == 0),
                "Invalid cohort sample")
    outputs, cached = {}, {}
    drafted = 0
    for row in jobs:
        cache = row["cached_tokens"]
        require(row["prompt_tokens"] == row["prefill_tokens"] + cache == prompt_tokens and
                0 <= cache <= prompt_tokens and (ram_restore or cache == 0) and
                row["prefill_chunk"] == 2048,
                "Invalid cohort job geometry")
        if ram_restore:
            require(row["live_cached_tokens"] == row["ssd_cached_tokens"] == 0,
                    "Expected RAM snapshots without live-session or SSD reuse")
        key = (row["rep"], row["user"])
        require(key not in outputs, "Duplicate cohort job")
        outputs[key] = row["output_ids"]
        cached[key] = cache
        drafted += row["mtp_drafted_tokens"]
    require(outputs.keys() == {(r, u) for r in range(reps) for u in range(users)},
            "Incomplete cohort")
    if mode == "mtp":
        require(drafted > 0, "MTP predictor unexercised")
    else:
        require(drafted == 0, "AR cohort drafted tokens")
    if ram_restore:
        require(reps >= 2 and any(cached[0, u] == 0 for u in range(users)) and
                all(cached[r, u] > 0 for r in range(1, reps) for u in range(users)),
                "Expected a cold request followed by verified RAM restores")
    return config, inputs, outputs, cached


def compare_cohort(paths, mode, prompt_tokens, *, seed=None, ram_restore=False):
    reference, candidate = (cohort(path, mode, prompt_tokens, seed=seed,
                                   ram_restore=ram_restore) for path in paths)
    require(reference[:2] == candidate[:2] and reference[3] == candidate[3],
            "Cohort workload or cache reuse mismatch")
    outputs, observed = reference[2], candidate[2]
    first = outputs[(0, 0)]
    if seed is None:
        require(all(t == first for t in outputs.values()), "Serial reference has output drift")
    differences = []
    for rep, user in sorted(observed):
        diff = first_difference(outputs[rep, user], observed[rep, user])
        if diff:
            differences.append(dict(rep=rep, user=user, **diff))
    return dict(status="regression" if differences else "pass", differences=differences)


def walk(path):
    config, identity, inputs, jobs, points, _ = read(path, "corpus-walk-core", "ar")
    require(config["users"] == config["repetitions"] == 1 and
            identity.get("measurement_contract") == "core-corpus-walk-v2",
            "Expected C1 core-corpus-walk-v2")
    for key in ("measurement_contract", "temporary_checkpoint_policy",
                "temporary_checkpoint_max_payload_bytes"):
        config[key] = identity[key]
    depth = list(range(2048, 262145, 2048))
    require([row["prompt_tokens"] for row in points] == depth and
            [n for n, _ in inputs] == depth and
            [row["prompt_tokens"] for row in jobs] == depth,
            "Expected every physical frontier from 2K through 256K")
    for point, job in zip(points, jobs, strict=True):
        require(point["prefill_tokens"] == 2048 and point["output_tokens"] == 128 and
                point["prefill_scope"] == "core_sync_elapsed" and
                point["cached_tokens"] + point["replayed_tokens"] == point["prompt_tokens"] - 2048 and
                job["mtp_drafted_tokens"] == 0,
                "Invalid corpus-walk phase accounting")
    config["restore_methods"] = [point["restore_method"] for point in points]
    return config, inputs, jobs, [
        dict(context=row["prompt_tokens"], prefill_ns=row["prefill_ns"], decode_ns=row["decode_ns"])
        for row in points]


def prefill(paths, max_loss_percent):
    arms = [walk(path) for path in paths]
    require(all(arm[:2] == arms[0][:2] for arm in arms[1:]), "Corpus-walk workload mismatch")
    reference = [row["output_ids"] for row in arms[0][2]]
    for arm in arms[1:]:
        require([row["output_ids"] for row in arm[2]] == reference, "Corpus-walk output drift")
    runs = [dict(case=case, candidate=case.startswith("candidate"),
                 performance_assessed=True, predeclared_process_warmup=False, points=arm[3])
            for case, arm in zip(CASES[2:], arms, strict=True)]
    rates = summarize(runs, [point["context"] for point in arms[0][3]], include_warmups=False)
    orders = rates["order_pair_delta_percent"]["PP"]
    checks = [dict(context="whole_curve", ab_percent=orders["a"], ba_percent=orders["b"])]
    for row in rates["context_orders"]:
        checks.append(dict(context=row["context"], ab_percent=row["AB"]["PP_delta_percent"],
                           ba_percent=row["BA"]["PP_delta_percent"]))
    return prefill_report(checks, max_loss_percent)


def prefill_report(checks, max_loss_percent):
    misses = [sum(check[k] < -max_loss_percent for k in ("ab_percent", "ba_percent"))
              for check in checks]
    status = "regression" if 2 in misses else "inconclusive" if 1 in misses else "pass"
    return dict(status=status, max_loss_percent=max_loss_percent, checks=checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="check", required=True)
    for mode in ("ar", "mtp"):
        numeric = commands.add_parser(mode, help=f"Compare matched {mode.upper()} cohorts")
        numeric.add_argument("reference", type=Path)
        numeric.add_argument("candidate", type=Path)
        numeric.add_argument("--prompt-tokens", type=int, default=8192,
                             help="Expected physical prompt length (default: 8192)")
        numeric.add_argument("--seed", type=int,
                             help="Require sampled cohorts with this explicit seed")
        numeric.add_argument("--ram-restore", action="store_true",
                             help="Require matched cold and RAM-restored repetitions")
    timing = commands.add_parser("prefill", help="Compare complete matched 256K ABBA walks")
    timing.add_argument("runs", nargs=4, type=Path, metavar="JSONL")
    timing.add_argument("--max-loss-percent", type=float, required=True)
    args = parser.parse_args()
    try:
        if args.check in ("ar", "mtp"):
            require(args.prompt_tokens > 0, "Expected a positive physical prompt length")
            require(args.seed is None or 0 <= args.seed <= 9223372036854775807,
                    "Expected a nonnegative signed 64-bit sampling seed")
            report = compare_cohort((args.reference, args.candidate), args.check,
                                    args.prompt_tokens, seed=args.seed, ram_restore=args.ram_restore)
        else:
            require(0 <= args.max_loss_percent < 100, "Expected a loss budget in [0, 100)")
            report = prefill(args.runs, args.max_loss_percent)
    except (OSError, ValueError, KeyError, TypeError) as error:
        report = dict(status="invalid", error=str(error))
    print(json.dumps(report, indent=2))
    return {"pass": 0, "regression": 1, "inconclusive": 2, "invalid": 2}[report["status"]]


if __name__ == "__main__":
    sys.exit(main())
