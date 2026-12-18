#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Reconcile visible Q2 answers after the sixth full prompt block."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from c1_attention import release
from c1_hc_quality import device_payload
import c1_q2_integrated as bench
import c1_task_replay as tasks
from report import check, read, sha

PLAN = "8fb4e08a09df85d3e447a1b70fc20f0c9e05fea30fcce3dfb1f990692f264614"
RUN = "g01-q2-boundary-http-20261218-r1"
ORDER = ("ar-auto", "mtp-auto", "mtp-panel", "mtp-hc", "mtp-both")


def summarize(cases):
    check(set(cases) == set(ORDER), "missing mode or selector")
    comparisons = {}
    for arm in ORDER:
        if arm == "mtp-auto":
            continue
        row = tasks.compare(cases["mtp-auto"], cases[arm])
        comparisons[arm] = {k: row[k] for k in ("identical_visible", "identical_counts", "regressions")}
    passed = sum(cases[k][t]["ok"] for k in ORDER for t in tasks.TASKS)
    visible = all(set(v["identical_visible"]) == set(tasks.TASKS) for v in comparisons.values())
    counts = all(set(v["identical_counts"]) == set(tasks.TASKS)
                 for k, v in comparisons.items() if k.startswith("mtp-"))
    return dict(passed=passed, total=len(ORDER)*len(tasks.TASKS), comparisons=comparisons,
                visible_parity=visible, mtp_count_parity=counts, qualified=visible and counts and passed == 15)


def report(evidence):
    scope = evidence / RUN
    remote = scope/"remote"
    prior = bench.report(evidence)
    plan, review, record = release(scope, PLAN, prior["window"])
    check(plan["bench_plan"] == bench.PLAN and plan["source"] == bench.BASE and
          plan["grader_sha256"] == sha(Path(tasks.score.__file__)) and
          sha(scope/"server-compact.json") == plan["build_proof_sha256"] and
          sha(remote/"review.stdout") == sha(scope/"offline-review.json") and
          sha(scope/"window.py") == plan["runner_sha256"], "HTTP provenance")
    proof = read(scope/"server-compact.json")
    check(sha256(device_payload(remote/"server", proof)).hexdigest() == bench.HIP == plan["server_hip"],
          "different HIP code")
    strong = read(remote/"strong-closure.json")
    check(len(strong["scans"]) == 2 and all(not (s["listening_ports"] or s["owned_pids"]
          or s["kfd"] or any(s["groups"].values())) for s in strong["scans"]), "HTTP retirement")
    check([s["name"] for s in plan["work"]] ==
          ["preflight-server"] + ["quality-q2-" + arm for arm in ORDER], "HTTP order")
    results, lengths = {}, {}
    for arm in ORDER:
        mode, variant = arm.split("-")
        name = "quality-q2-" + arm
        env = read(remote/(name+"-command.json"))["env"]
        bench.switches(env, variant)
        ready = read(remote/(name+".ready.json"))
        check(read(remote/(name+".server-identity.json")) in strong["owned_identities"]
              and read(remote/(name+".server-exit.json"))["exit"] == 0
              and ready["ready"] and ready["scheduler"]["policy"] == "cold-exclusive", name)
        argv = read(remote/(name+".argv.json"))
        check(("--mtp" in argv) == (mode == "mtp") and
              all(argv[argv.index(k)+1] == value for k, value in {
                  "--context": "262273", "--rope-scaling": "yarn2", "--max-active": "1",
                  "--prefill-chunk": "2048", "--prefill-capacity": "2048", "--kv-live-session-cache": "off",
                  "--kv-cache-ram-mb": "0", "--model": plan["model_assets"]["qwen_q2"]["path"],
                  "--thinking": "off"}.items()), "server configuration")
        records = read(remote/(name+".result.json"))
        for k, rec in records.items():
            if rec["status"] == 200:
                n = rec["output"]["usage"]["prompt_tokens"]
                check(12288 < n < 14336 and lengths.setdefault(k, n) == n, "prompt length changed")
        results[arm] = tasks.answers(records, review["cases"][name], dict(plan, reference_tokens=lengths),
                                     mode, full_chunks=6)
    verdict = summarize(results)
    check(review["all_tasks_passed"] == (verdict["passed"] == 15), "task grading disagreement")
    return dict(source=bench.BASE, window=record, prompts=lengths, cases=results, bench_plan=bench.PLAN,
                inputs=plan["reference_inputs"], binary=proof["sha256"], hip_sha256=bench.HIP, **verdict)


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), sort_keys=True, indent=2))
