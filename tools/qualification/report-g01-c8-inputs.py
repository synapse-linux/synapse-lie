#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Rebuild the Halo G01 Q2 input crossover from a closed window, offline."""
import argparse
import hashlib
import json
from pathlib import Path


def check(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_bytes())


def rows(records, event):
    selected = sorted((r for r in records if r["event"] == event), key=lambda r: r["user"])
    check([r["user"] for r in selected] == list(range(8)), f"incomplete {event} cohort")
    return selected


def sample(path, prompts, reference, build, mode):
    records = [json.loads(line) for line in path.read_bytes().splitlines()]
    identity = records[0]
    required = dict(event="identity", suite="core", mode=mode, users=8, build_id=build,
                    prefill_chunk=2048, prefill_capacity=2048, context_capacity=16384,
                    cohort_prompt_tokens=8192, cohort_stride_tokens=8192, cache_policy="off",
                    rope_scaling="native", live_session_cache=False, diagnostics_enabled=True,
                    warmups=0, repetitions=1, output_limit=128, synthetic=False)
    for key, value in required.items():
        check(identity.get(key) == value, f"{path.name} changed {key}")
    check(identity["generation"]["temperature"] == 0, "expected greedy generation")
    check(records[-1]["event"] == "complete" and records[-1]["exit_code"] == 0, "incomplete run")
    inputs = rows(records, "input")
    jobs = rows(records, "job")
    check([r["physical_ids"] for r in inputs] == prompts, "different ordered physical prompts")
    check(all(r["cached_tokens"] == 0 and r["prefill_tokens"] == 8192 for r in jobs), "reuse")
    ids = [r["output_ids"] for r in jobs]
    check(ids == reference and all(len(seq) == 128 for seq in ids), "output divergence")
    offered = sum(j["mtp_drafted_tokens"] for j in jobs)
    accepted = sum(j["mtp_accepted_tokens"] for j in jobs)
    check(0 <= accepted <= offered and bool(offered) == (mode == 'mtp'), "speculation counts")
    point, = [r for r in records if r["event"] == "sample"]
    diag = point["diagnostics"]
    calls = point["decode_batches"] + point["decode_single_calls"]
    check(point["output_tokens"] == 1024 and diag["valid"]
          and min(calls, diag["decode_ns"], diag["prefill_ns"]) > 0, "invalid phase totals")
    return dict(log_sha256=sha(path), calls=calls, accepted=accepted, offered=offered,
                decode_ns=diag["decode_ns"], prefill_ns=diag["prefill_ns"],
                unique_ids=[len(set(seq)) for seq in ids],
                period_two_users=[i for i, seq in enumerate(ids) if seq[2:] == seq[:-2]],
                exact_output_ids=1024)


def report(scope):
    root = scope / "remote"
    post = read(scope / "post-release.json")
    release = read(root / "release.json")
    closure = read(root / "strong-closure.json")
    plan = read(root / "plan.json")
    check(post["passed"] and post["scans"] == [dict(owned=[], kfd=[])] * 2
          and post["release_sha256"] == sha(root / "release.json"), "release")
    check(release["strong_closure_sha256"] == sha(root / "strong-closure.json")
          and release["plan_sha256"] == closure["plan_sha256"] == sha(root / "plan.json")
          and not closure["failure"] and closure["model_metadata_unchanged"]
          and closure["retirement_passed"] and closure["registry_owned"], "closure")
    for filename, digest in closure["artifact_hashes"].items():
        check(Path(filename).name == filename and sha(root / filename) == digest, filename)
    check(read(root / "review-exit.json")["actual_exit_code"] == 0
          and sha(scope / "offline-matched-comparison.json") == sha(root / "matched-comparison.json"),
          "independent replay")
    proof = plan["build_proof"]
    binary = plan["assets"]["candidate"]
    build = binary["identity"]["build_id"]
    check(proof["cohort_sha256"] == binary["sha256"] == sha(root / "synapse-lie-bench"),
          "cohort executable")
    cases = {}
    for key, ref in plan["references"].items():
        path = root / ref["file"]
        check(sha(path) == ref["sha256"], "reference input")
        ids = read(path)
        check(len(ids) == 65536, "physical input length")
        prompts = [ids[i:i+8192] for i in range(0, len(ids), 8192)]
        check(len(set(map(tuple, prompts))) == 8, "expected distinct prompts")
        cases[key] = dict(input_sha256=ref["sha256"], historical_log_sha256=ref["log_sha256"],
                          ar=[], mtp=[])
        for arm in plan["work"][1:]:
            mode, corpus, _ = arm["name"].split("-")
            if corpus != key:
                continue
            log = root / (arm["name"] + ".jsonl")
            cases[key][mode].append(sample(log, prompts, ref["output"], build, mode))
    order = [w["name"] for w in plan["work"][1:]]
    check(order == ["ar-dec11-a", "mtp-dec04-a", "mtp-dec11-a", "mtp-dec11-b", "mtp-dec04-b",
                    "ar-dec04-a"], "unexpected crossover order")
    check(cases["dec04"]["input_sha256"] != cases["dec11"]["input_sha256"], "duplicate input")
    return dict(source=build, frontend_sha256=proof["source_sha256"], bench_sha256=binary["sha256"],
                hip_image_sha256=proof["hip_fatbin_sha256"], plan_sha256=release["plan_sha256"],
                release_sha256=post["release_sha256"], verified_files=len(closure["artifact_hashes"]),
                scope=scope.name, model="Qwen3.8 Flash Next Antirez Q2", users=8,
                prompt_tokens_per_user=8192, chunk=2048, tg_per_user=128, order=order,
                timer="Shared core diagnostics, total tokens divided by aggregate phase time",
                cases=cases)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scope", type=Path)
    print(json.dumps(report(parser.parse_args().scope), indent=2, sort_keys=True))
