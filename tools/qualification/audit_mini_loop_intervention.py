# SPDX-License-Identifier: MIT
"""Attribute a scored Cython trial to a physical loop intervention, including unlogged retries."""
import argparse
import json
from pathlib import Path
import struct
import subprocess
import tempfile

from audit_mini_close_replays import LOOP, audited_stage
from audit_mini_early_reasoning_budget import EVIDENCE, REPORTS, SUFFIX, read, require, sha


def detector(ids, reasoning_tokens, tmp):
    tmp.write_text(json.dumps(ids))
    report = json.loads(subprocess.check_output([LOOP, tmp, str(reasoning_tokens)], timeout=30))
    require(report["observed_tokens"] == len(ids), "truncated physical replay")
    return report


def measure_close(ids, tmp):
    require(SUFFIX[1] in ids, "missing reasoning close marker")
    end = ids.index(SUFFIX[1]) - 1
    require(end >= 0 and tuple(ids[end:end+len(SUFFIX)]) == SUFFIX, "physical reasoning close")
    r = detector(ids[:end], end, tmp)
    require(r["last_suffix_active"] and r["last_end"] == end,
            "closure did not follow a committed repeating suffix")
    return dict(committed_tokens_before_close=end, period=r["last_period_tokens"],
                close_tokens=len(SUFFIX), subsequent_output_tokens=len(ids)-end-len(SUFFIX))


def diagnostic_controls():
    historical = read(REPORTS / "mini-cython-loop-action-r1335-2026-11-21.json")
    stage, _ = audited_stage(EVIDENCE / "mini-cython-loop-action-20261121-r1335", historical["plan_sha256"])
    plan = read(stage / "plan.json")
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        sample = Path(tmp) / "tokens.json"
        for case, prior in zip(plan["cases"], historical["cases"], strict=True):
            if case["action"] != "close":
                continue
            preset = stage / case["file"]
            capture = stage / "capture" / preset.name.removesuffix(".case.json") / "continuation-output.i32"
            require(sha(preset) == plan["staged_sha256"][preset.name] and
                    sha(capture) == prior["output_sha256"] and case["seed"] == prior["seed"],
                    "matched original diagnostic")
            prefix = read(preset)["prefix_ids"]
            tokens = [t for t, in struct.iter_unpack("<i", capture.read_bytes())]
            row = measure_close(prefix + tokens, sample)
            require(row["subsequent_output_tokens"] == prior["newly_generated"] and
                    row["close_tokens"] == prior["forced_close_tokens"], "diagnostic control")
            rows.append(dict(seed=case["seed"], **row))
    return rows


def audit(folder):
    stage = folder / folder.name
    closure = read(folder / "collection-verification.json")
    require(closure["inventory_verified"] and closure["external_passed"] and
            sha(stage / "strong-closure.json") == closure["strong_sha256"] and
            sha(stage / "release.json") == closure["release_sha256"] and
            sha(stage / "plan.json") == closure["plan_sha256"], "collected receipts")
    inventory = read(stage / "strong-closure.json")["artifact_hashes"]

    def checked(file):
        require(sha(file) == inventory[str(file.relative_to(stage))], "artifact " + file.name)
        return read(file)

    task = "build-cython-ext"
    plan = read(stage / "plan.json")
    require(plan["evaluation"]["selected_tasks"] == [task], "scope must be the original Cython task")
    q = stage / "q2"
    receipt, = (q / "benchmark/jobs").glob("*/*__*/result.json")
    result = checked(receipt)
    before, after = (checked(q / f"{task}-{side}.json") for side in ("before", "after"))
    policy = after["token_loops"]["policy"]
    require(before["token_loops"]["policy"] == policy and
            policy["mode"] in ("report", "close-reasoning") and
            (policy["max_period"], policy["min_repetitions"], policy["min_tokens"]) == (256, 4, 128),
            "server loop policy differs from the replay detector")
    max_burst = before["backend"]["max_decode_output_tokens"]
    require(before["backend"]["mtp"] and 0 < max_burst == after["backend"]["max_decode_output_tokens"],
            "embedded MTP and its physical burst bound")
    lo, hi = (r["completions"]["last"]["job_id"] for r in (before, after))
    inventory_jobs = {}
    for path in (q / "request-witness").glob("*.0.witness.json"):
        witness = checked(path)
        job = witness["job_id"]
        if lo < job <= hi:
            require(job not in inventory_jobs and witness["retired"] and witness["physical_ids_complete"],
                    "ambiguous or incomplete physical request")
            inventory_jobs[job] = (witness, path)
    require(sorted(inventory_jobs) == list(range(lo + 1, hi + 1)), "missing physical request")
    require(sha(LOOP) == "88b4f0bc090152b7e84c8cbe24a3cb4f486889244d83baa34ed8ae7bad66abb2",
            "original detector binary")
    historical = read(REPORTS / "mini-cython-loop-action-r1335-2026-11-21.json")
    original = historical["original_alert"]
    interventions = []
    active_bounds = None
    with tempfile.TemporaryDirectory() as tmp:
        sample = Path(tmp) / "tokens.json"
        for job, (witness, path) in sorted(inventory_jobs.items()):
            require(witness["reasoning_token_limit"] == 0, "explicit budget confounds attribution")
            forced = witness["forced_reasoning_tokens"]
            is_original = (folder.name == historical["source_task_scope"] and job == original["job"])
            if not forced and not is_original:
                continue
            ids = checked(path.with_name(path.name.replace(".witness.json", ".output.json")))
            require(len(ids) == witness["output_tokens"], "output length")
            if is_original:
                first = original["detected"]
                last = first + max_burst - 1
                require(witness["reasoning_tokens"] == len(ids) and last < len(ids) and
                        detector(ids[:first-1], first-1, sample)["episodes"] == 0, "first hidden alert")
                for end in range(first, last + 1):
                    r = detector(ids[:end], end, sample)
                    require(r["last_suffix_active"] and r["episodes"] == 1 and
                            r["last_start"] == original["start"] and r["last_period_tokens"] == original["period"],
                            "cycle broke before a possible MTP boundary")
                active_bounds = dict(job=job, earliest_end=first, latest_end=last,
                                     original_output_tokens=len(ids), remaining_at_latest=len(ids)-last)
            if forced:
                require(policy["mode"] == "close-reasoning" and forced == len(SUFFIX),
                        "unexpected or incomplete forced close")
                interventions.append(dict(job=job, finish=witness["finish"], **measure_close(ids, sample)))
    total_forced = after["scheduler"]["forced_reasoning_tokens"] - before["scheduler"]["forced_reasoning_tokens"]
    require(sum(i["close_tokens"] for i in interventions) == total_forced, "aggregate intervention count")
    return dict(scope=folder.name, plan_sha256=closure["plan_sha256"], receipt_sha256=sha(receipt),
                reward=(result.get("verifier_result") or {}).get("rewards"),
                exception=(result.get("exception_info") or {}).get("exception_type"),
                loop_policy=policy["mode"], physical_requests=len(inventory_jobs), max_mtp_burst=max_burst,
                reasoning_episodes=after["token_loops"]["reasoning_episodes"]-before["token_loops"]["reasoning_episodes"],
                original_first_alert_bounds=active_bounds, observed_interventions=interventions)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("trials", type=Path, nargs="+")
    trials = parser.parse_args().trials
    print(json.dumps(dict(scored_trials=[audit(folder.resolve()) for folder in trials],
                          forced_prefix_diagnostic_controls=diagnostic_controls()), indent=2))
