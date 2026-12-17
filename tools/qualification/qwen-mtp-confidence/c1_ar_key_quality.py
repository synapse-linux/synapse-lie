#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Recheck key loading in the HTTP path on the same GPU image as the timing run."""
import argparse
import json
from pathlib import Path

import c1_ar_key_target as timing
import c1_task_replay as tasks
from c1_attention import release
from c1_hc_quality import FIXTURE, device_payload, digest
from report import check, read, sha

PLAN = "f48587a5ccec28415c638dc4017f73e6493590af453c2a05f71ecb23df4c3425"
ORDER = ("ar-control", "ar-prefetch", "mtp-control")


def submissions(arm, lines):
    check(arm in ORDER, "unknown arm")
    expected = "ordinary" if arm == "ar-control" else "prefetch"
    marks = [line for line in lines if line.startswith("G01_KEY")]
    check(marks == [f"G01_KEY {expected} 1 1"] * (12 * len(tasks.TASKS)),
          "unexpected submission count, shape, route or return")
    return dict(route=expected, returned=len(marks))


def report(evidence):
    root = evidence / "g01-q2-ar-key-quality-20261217-r1"
    base = evidence / "g01-q2-hc-auto-20261217-r1"
    bench = device_payload(base / "remote/bench", read(base / "compact.json"))
    return replay(evidence, root, PLAN, timing.report(evidence), "q2", bench,
                  read(base / "proof.json")["server"])


def replay(evidence, root, signature, prior, model, bench_image, server_sha, *, backing=None):
    remote = root / "remote"
    control = evidence / "g01-unified-gdn-q2-automatic-quality-20261216-r1"
    plan, review, record = release(root, signature, prior["window"])
    original = read(control / "plan.json")
    proof = read(root / "compact.json")
    check(plan["bench_plan"] == prior["window"]["plan_sha256"] and plan["source"] == prior["source"]
          and sha(root / "compact.json") == plan["build_proof_sha256"]
          and plan["reference_quality_plan"] == FIXTURE == sha(control / "plan.json")
          and plan["observer_sha256"] == sha(Path(__file__).with_name("c1_ar_key_observer.c"))
          and sha(remote / "review.stdout") == sha(root / "offline-review.json")
          and sha(remote / "serve-staggered.py") == original["assets"]["driver"]["sha256"]
          and sha(root / "window.py") == plan["runner_sha256"], "wrong provenance")
    for k in ("model_assets", "reference_inputs", "reference_tokens", "grader_sha256"):
        check(plan[k] == original[k], "fixture changed " + k)
    server = device_payload(remote / "server", proof)
    check(digest(server) == plan["server_hip"] and proof["original"] == server_sha,
          "server image changed")
    if model == "q4":
        check(backing and plan["storage"] == backing, "Q4 backing changed")
        # Q4 used the uncompressed native benchmark. Its exact section size
        # and digest have already been checked by the timing replay.
        check([len(server), digest(server)] == prior["hip"] and bench_image.find(server) % 4096 == 0,
              "native Q4 benchmark and server images differ")
    else:
        check(model == "q2" and server == bench_image, "compact Q2 device image changed")
    closed = read(remote / "strong-closure.json")
    check(len(closed["scans"]) == 2 and all(not (s["listening_ports"] or s["owned_pids"]
          or s["kfd"] or any(s["groups"].values())) for s in closed["scans"]), "incomplete retirement")
    prefix = f"quality-{model}-"
    check([s["name"] for s in plan["work"]] ==
          ["preflight-server"] + [prefix + arm for arm in ORDER], "unexpected order")
    results, calls, prep = {}, {}, {}
    for arm in ORDER:
        key = prefix + arm
        env = read(remote / (key+"-command.json"))["env"]
        expected = {"LIE_DIAG_F32_AR_KEY_PREFETCH": "1"} if arm == "ar-prefetch" else {}
        check({k: v for k, v in env.items() if k.startswith("LIE_")} == expected, "extra selector")
        ready = read(remote / (key+".ready.json"))
        check(read(remote / (key+".server-identity.json")) in closed["owned_identities"]
              and read(remote / (key+".server-exit.json"))["exit"] == 0
              and ready["ready"] and ready["scheduler"]["policy"] == "cold-exclusive", key)
        results[arm] = tasks.answers(read(remote / (key+".result.json")), review["cases"][key],
                                     plan, arm.split("-")[0])
        lines = (remote / (key+".server.log")).read_text().splitlines()
        calls[arm] = submissions(arm, lines)
        prep[arm] = tasks.preparation(lines)
    comparison = tasks.compare(results["ar-control"], results["ar-prefetch"])
    check(all(set(comparison[k]) == set(tasks.TASKS) for k in ("identical_visible", "identical_counts"))
          and prep["ar-control"] == prep["ar-prefetch"] and review["all_tasks_passed"]
          and not review["regressions"] and all(t["ok"] for a in ORDER for t in results[a].values()),
          "task regression or changed AR preparation")
    return dict(window=record, source=prior["source"], device_sha256=plan["server_hip"],
                prompts=plan["reference_tokens"], inputs=plan["reference_inputs"],
                cases=results, submissions=calls, bench_plan=plan["bench_plan"],
                visible=comparison["identical_visible"], counts=comparison["identical_counts"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("evidence", type=Path)
    print(json.dumps(report(parser.parse_args().evidence), indent=2, sort_keys=True))
