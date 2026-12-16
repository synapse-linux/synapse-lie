#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the eight sealed host argument vectors with the synthetic provider only."""
import argparse
import json
import os
from pathlib import Path
import runpy
import subprocess

from c8_retained import PLAN_RELEASE, rebuild
from report import check, read, sha

EXCLUDED = {"provider", "state_format", "dense_sampling", "source_pin", "build_id",
            "mtp_model", "synthetic", "ownership"}


def client_contract(historical, current):
    """Check all prompt witnesses, without comparing synthetic and model outputs."""
    a, b = historical[0], current[0]
    check(not a["synthetic"] and b["synthetic"] and b["provider"] == "bench-fixture-NOT-INFERENCE",
          "expected the synthetic bench fixture")
    for key in (a.keys() | b.keys()) - EXCLUDED:
        check(key in a and key in b and a[key] == b[key], "changed identity "+key)
    inputs = [[r for r in run if r["event"] == "input"] for run in (historical, current)]
    check(inputs[0] == inputs[1] and [i["user"] for i in inputs[1]] == list(range(8)),
          "physical input mismatch")
    jobs = [r for r in current if r["event"] == "job"]
    check([j["user"] for j in jobs] == list(range(8)), "wrong users")
    for row, job in zip(inputs[1], jobs, strict=True):
        check(job["output_ids"][0] == row["physical_ids"][0] % 256 and len(job["output_ids"]) == 128
              and job["prompt_tokens"] == job["prefill_tokens"] == 8192 and job["prefill_calls"] == 4
              and job["cached_tokens"] == 0, "client row accounting")
    return [r["physical_ids_sha256"] for r in inputs[1]]


def run(evidence, build, out):
    bench, native = build/"test-synthetic-lie-bench", build/"synapse-lie-bench-report"
    legacy = runpy.run_path(str(Path(__file__).resolve().parents[2]/"bench-report.py"))
    env = dict(os.environ, HIP_VISIBLE_DEVICES="-1", ROCR_VISIBLE_DEVICES="-1", CUDA_VISIBLE_DEVICES="-1")
    out.mkdir(exist_ok=False)
    results = {}
    for case in PLAN_RELEASE:
        root = evidence/"g01-c8-reference-audit-20261216-r1/receipts"/case
        rebuild(root)
        for step in read(root/"plan.json")["work"][1:]:
            name = step["name"]
            path = out/(name+".jsonl")
            argv = [str(bench), *step["argv"][1:]]
            for flag, value in (("--model", ":physical-cohort:"), ("--output", str(path)),
                                ("--tokens-file", str(root/"tokens.json"))):
                argv[argv.index(flag)+1] = value
            # The CPU fixture defaults to off. Pin the retained identity explicitly.
            argv += ["--thinking", "on"]
            subprocess.run(argv, env=env, check=True, timeout=30)
            original = root/path.name
            rows = [list(map(json.loads, f.read_bytes().splitlines())) for f in (original, path)]
            digests = client_contract(*rows)
            for label, source in (("archived", original), ("synthetic", path)):
                target = out/(name+"-"+label)
                subprocess.run([str(native), str(source), "--output", str(target)],
                               env=env, check=True, timeout=30)
                a = read(target/"summary.json")["primary"]["configurations"][0]
                b = legacy["read_result"](source)["configurations"][0]
                check(a["cohort_input_sha256"] == b["cohort_input_sha256"] == digests and
                      a["cohort_output_ids"] == b["cohort_output_ids"] and
                      len(a["cohort_output_ids"]) == 8, "report disagreement")
            results[name] = digests
    check(len(results) == 8, "missing arm")
    return dict(synthetic=True, bench_sha256=sha(bench), report_sha256=sha(native),
                matched_input_rows=sum(map(len, results.values())), inputs=results)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("evidence", "build", "output"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    print(json.dumps(run(args.evidence, args.build, args.output), indent=2, sort_keys=True))
