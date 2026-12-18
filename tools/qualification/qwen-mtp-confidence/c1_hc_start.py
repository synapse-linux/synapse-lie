#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the private Q2 C1 residual comparison after verified retirement."""
import hashlib
import json
from pathlib import Path
import re
from statistics import median
import sys

from c1_ar_native import common_dense, compare_images, measure
from c1_attention import release
from report import check, read, sha

PLAN = "3dcf9e76be55dcdc48b42bb0ad8665a98d03ec1b9156da8c827d0da0a374b335"
SELECTOR = "LIE_DIAG_QWEN_Q2_MTP_SHORT_HC"
ROUTES = {"R": "ar-base", "A": "mtp-base", "B": "mtp-trial"}


def capture(lines, arm):
    """Compare only submitted prefill work and complete typed state."""
    frontier = read_frontier(lines, 128 if arm == "R" else 135)
    check(frontier["calls"] == ([46, 0, 0] if arm == "A" else [0, 46, 46]), "wrong HC submissions")
    return frontier


def read_frontier(lines, expected_sections):
    """Parse the shared typed layout. Each experiment validates its own HC submissions."""
    marks = [line.split()[1:] for line in lines if line.startswith("G01_HC ")]
    parts = [line.split() for line in lines if line.startswith("G01_PART ")]
    check(len(marks) == 1 and len(marks[0]) == 6, "ambiguous prefill count")
    ordinary, producer, resume, sections, vocab, logits = marks[0]
    calls = list(map(int, (ordinary, producer, resume)))
    check(all(value >= 0 for value in calls), "negative HC count")
    check(int(sections) == len(parts) == expected_sections
          and int(vocab) == 248320 and re.fullmatch("[0-9a-f]{64}", logits), "wrong frontier")
    for i, part in enumerate(parts):
        check(len(part) >= 8 and int(part[1]) == i and len(part) == 8 + int(part[5])
              and 0 <= int(part[5]) <= 4 and int(part[-2]) > 0
              and re.fullmatch("[0-9a-f]{64}", part[-1]), "bad section descriptor")
    return dict(calls=calls, sections=len(parts), logits=logits, vocabulary=int(vocab),
                state_sha256=hashlib.sha256(json.dumps(parts).encode()).hexdigest())


def verify_frontiers(frontiers):
    check(len({row["logits"] for row in frontiers.values()}) == 1, "logits differ")
    check(frontiers["mtp-base"]["state_sha256"] == frontiers["mtp-trial"]["state_sha256"],
          "MTP state differs")


def paired(runs):
    result = {}
    for phase in ("pp", "tg"):
        pairs = {key: [runs[f"timing-q2-{key}-{suffix}"][phase] for suffix in "ab"]
                 for key in ROUTES.values()}
        control, trial = pairs["mtp-base"], pairs["mtp-trial"]
        result[phase] = dict(process_medians=pairs,
                             paired_pct=[100 * (y/x - 1) for x, y in zip(control, trial, strict=True)],
                             median_of_medians={k: median(v) for k, v in pairs.items()},
                             pooled_pct=100 * (median(trial)/median(control) - 1))
    return result


def report(scope):
    plan, review, record = release(scope, PLAN)
    reference = scope.with_name("g01-ar-key-lookahead-20261217-r1") / "remote" / "bench"
    images = compare_images(reference, scope / "remote/bench")
    return replay(scope, plan, review, record, images, automatic=False)


def replay(scope, plan, review, record, images, *, automatic):
    remote = scope / "remote"
    tokens = read(remote / "tokens.json")
    proof = read(scope / "proof.json")
    check(sha(scope / "proof.json") == plan["build_receipt_sha256"]
          and proof["signature"] == sha(scope / "image.json")
          and proof["binary_sha256"] == sha(remote / "bench")
          and proof["probe"] == sha(Path(__file__).with_name("c1_hc_witness.c")), "bad build receipt")
    order, frontiers, runs, ledgers = ["preflight-bench"], {}, {}, []
    for kind, suffix, arms in (("probe", "p", "RAB"), ("timing", "a", "RAB"), ("timing", "b", "BAR")):
        for arm in arms:
            route = ROUTES[arm]
            mode = route.split("-")[0]
            key = f"{kind}-q2-{route}-{suffix}"
            order.append(key)
            cmd = read(remote / (key + "-command.json"))
            env = dict(PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib")
            if automatic and arm == "A":
                env[SELECTOR] = "0"
            if not automatic and arm == "B":
                env[SELECTOR] = "1"
            probe = kind == "probe"
            if probe:
                env["G01_CAPTURE_HC"] = "1"
            check(cmd["env"] == env and ("--mtp" in cmd["argv"]) == (mode == "mtp"), key)
            events = list(map(json.loads, (remote / (key + ".jsonl")).read_bytes().splitlines()))
            check(events[0]["build_id"] == proof["source"], key)
            rows = measure(events, mode, tokens, plan["archived_outputs"]["q2"],
                           plan["expected_counts"]["q2-"+mode], capture=probe)
            lines = (remote / (key + ".stderr")).read_text().splitlines()
            if probe:
                frontiers[route] = capture(lines, arm)
                independent = {k: v for k, v in frontiers[route].items() if k != "calls"}
                check(independent == review["frontier"][route], "inconsistent state review")
            else:
                check(not any(line.startswith(("G01_HC", "G01_PART")) for line in lines),
                      "timing contains capture")
                ledger, = [e["kernel_plan"] for e in events if e["event"] == "kernel_dispatch"]
                ledgers.append(common_dense(ledger, mode == "mtp"))
                runs[key] = rows
    verify_frontiers(frontiers)
    check(order == [s["name"] for s in plan["work"]] and runs == review["runs"]
          and all(row == ledgers[0] for row in ledgers), "review or dense dispatch differs")
    return dict(window=record, source=proof["source"], bench_sha256=proof["binary_sha256"],
                probe_sha256=proof["probe"], device_comparison=images,
                tokens_sha256=plan["tokens_sha256"], criterion=plan["qualification"]["criterion"],
                process_order=order[1:], dense_prefill=ledgers[0], frontiers=frontiers,
                runs=runs, paired=paired(runs))


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, sort_keys=True))
