#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay the Q4 10K target prefill experiment with independent phase decisions."""
import json
from pathlib import Path
import sys

from compare_frontiers import check_receipts
from comparison import measure
from cut_report import verified_storage
from device import compare_device
from frontiers import read, digest, require
import result
import screen

PLAN = "81bac3f3ec4dc5df743490f2638fa74dd3e2691f173ec0bec3f6dfe00dc5d41a"


def dispatch(rows):
    by_arm = {}
    for arm in screen.CROSS:
        chunks = rows["probe-" + arm]["dispatch"]
        by_arm[arm] = [[v[7], v[8], sum(v[9:])] for v in chunks]
    expected = [[36, 47, 96]] * 4
    observed = [by_arm[k][-1] for k in screen.CROSS]
    return dict(first_four_match=all(v[:4] == expected for v in by_arm.values()),
                fifth=dict(zip(screen.CROSS, observed)),
                fifth_match=observed == [[36, 47, 96], [0, 0, 96], [36, 0, 96], [0, 47, 96], [36, 47, 96]])


def contrasts(rows, outputs, end):
    data, pair = measure(rows, outputs, end, screen.CROSS)

    def effect(left, right):
        baseline = data["within_arm"][left]
        candidate = data["within_arm"][right]
        diff = pair(left, right)
        stable = baseline["stable_ids"] and candidate["stable_ids"]
        common = stable and all(x["different_positions"] == 0 for x in diff["output"])
        timed = [rows[f"walk-{arm}-{order}"] for arm in (left, right) for order in ("a", "b")]
        work = {(row["calls"], row["drafted"], row["accepted"]) for row in timed}
        # A change in the generated stream cannot invalidate a PP timing.
        # It *does* prevent attributing the TG difference to a faster kernel.
        diff["pp"]["same_prompt"] = len({row["input_sha256"] for row in timed}) == 1
        diff["tg"]["common_output"] = common
        diff["tg"]["same_call_and_draft_counts"] = len(work) == 1
        return diff

    # The interaction is visible only if the two conditional effects
    # are kept separate. Avoid pooling across the two counter-orders.
    data["vs_wide"] = {arm: effect("mtp-wide", arm) for arm in screen.CROSS[2:]}
    data["panel_given_hc"] = effect("mtp-hc", "mtp-both")
    data["hc_given_panel"] = effect("mtp-panel", "mtp-both")
    data["vs_ar"] = {arm: effect("ar-ref", arm) for arm in screen.CROSS[1:]}
    return data


def receipt(stage, plan, review, storage):
    root = stage/"remote"
    info = check_receipts(stage, PLAN, ("preflight-probe", *review.ORDER),
                          bind_details=screen.bind_details)
    info["order"] = [s["name"] for s in plan["work"]]
    info["details"] = digest(root/"closure-details.json")
    details = read(root/"closure-details.json")
    for action in ("copies", "recopy", "retained-copies", "preview", "settle", "verify-remote", "settled"):
        require((stage/(action+".exit")).read_text().strip() == "0", action)
    for name, status in details["phases"].items():
        require(status.items() <= read(root/(name+"-exit.json")).items(), "phase record "+name)
    require(storage.policy() == plan["retention"] and
            digest(screen.ROOT.parents[4]/"qwen-mtp-confidence/c1_task_score.py") ==
            plan["qualification"]["grader"], "storage or grader")
    return info


def report(evidence, validation):
    review, storage = screen.load(screen.reviewer), screen.load(screen.stage)
    stage = evidence / screen.LABEL
    root = stage/"remote"
    plan = read(stage/"plan.json")
    info = receipt(stage, plan, review, storage)
    inventory = verified_storage(stage, storage, {f.name for f in root.iterdir()} - set(storage.KEEP))
    previous = evidence / "g01-q4-integrated-10k-20261217-r2"
    prev = read(validation/"g01-halo-q4-10k-integrated-2026-12-17.json")
    require(digest(previous/"remote/release.json") == plan["predecessor_release_sha256"] ==
            prev["receipt"]["release"] and digest(previous/"remote/strong-closure.json") ==
            plan["predecessor_strong_sha256"] == prev["receipt"]["strong"] and
            digest(previous/"bench") == prev["build"]["sha256"]["bench"], "previous native build")
    build = result.binaries(stage, plan, build=screen.BUILD, reviewer=screen.reviewer().encode())
    checked = compare_device(previous/"bench", root/"bench")
    require(checked == read(stage/"device.json") and
            [x[1] for x in checked] == read(stage/"compact.json")["objects"], "device code")
    build.update(device_check_sha256=digest(stage/"device.json"), previous_build=prev["build"]["source"],
                 matched_text_notes=len(checked))
    rows = review.review(root, PLAN)
    require(rows == read(root/"review.stdout"), "review replay")
    outputs = {}
    for name in review.ORDER:
        outputs[name], = [v["output_ids"] for v in result.records(root, name) if v["event"] == "job"]
    end, scores = result.responses(evidence, validation, root, rows, outputs, arms=screen.TASKS)
    return dict(schema="g01.q4.shared.10k.v1", promoted=False, label=storage.LABEL, receipt=info,
                storage=inventory, build=build, rows=rows, quality=scores, dispatch=dispatch(rows),
                comparisons=contrasts(rows, outputs, end))


if __name__ == "__main__":
    print(json.dumps(report(*map(Path, sys.argv[1:])), indent=2, sort_keys=True))
