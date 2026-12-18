#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Replay integrated Halo Q2 first and late prefill choices. Diagnostic only."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from c1_attention import release
from c1_factored_walk import ARCHIVE
from c1_hc_quality import device_payload
import c1_q2_boundary as boundary
import c1_q2_first_release as early
import c1_q2_routes32 as late
from c8_retained import id_hash
from report import check, read, sha

PLAN = "eda2336e3e75662c71fdd7b5a44915135341bcf92d90a6e7dc698f8cb1c4a584"
RUN = "g01-q2-prompt-split-state-20261218-r1"
BUILD = "4c5c78840dda11eabc7263159169b4e047b3a4dc"
HIP = "dd90a28b8680464667b7c9ac9a5410cf156891fe0ec7abb11bdcedacf929c0f6"
ORDER = ("ar", "control", "first", "late", "both")
FIRST = "LIE_DIAG_QWEN_Q2_MTP_FIRST_HC"
LATE = "LIE_DIAG_QWEN_Q2_MTP_32K"
DEPTHS = late.DEPTHS


def expected(arm, depth):
    """Panel16 submissions, ordinary HC, deferred producer and resume calls."""
    check(arm in ORDER and depth in DEPTHS, "unexpected experiment")
    if depth == 2048 and arm in ("control", "late"):
        return [36, 46, 0, 0]
    if depth > 12288 and arm in ("control", "first"):
        return [0, 46, 0, 0]
    return [36, 0, 46, 46]


def check_switches(arm, env, baseline):
    # The AR run deliberately sets both options. Its dispatch must stay unchanged.
    extra = {}
    if arm in ("ar", "first", "both"):
        extra[FIRST] = "1"
    if arm in ("ar", "late", "both"):
        extra[LATE] = "1"
    check(arm in ORDER and FIRST not in baseline and LATE not in baseline
          and env == {**baseline, **extra}, "wrong selector or unrelated switch")


def compare(probes, cold, continuation):
    """Report each decision independently, including bad results of a valid run."""
    check(set(probes) == set(ORDER), "missing selection")
    checks = dict(routes=True, logits=True, mtp_state=True, previous_first=True, previous_late=True)
    for arm, probe in probes.items():
        check(len(probe["calls"]) == len(probe["state"]) == len(DEPTHS), "missing boundary")
        for n, calls, state in zip(DEPTHS, probe["calls"], probe["state"], strict=True):
            check(state["calls"] == calls[1:] and state["sections"] == (128 if arm == "ar" else 135),
                  "wrong state type or call counters")
            checks["routes"] &= calls == expected(arm, n)
        first = "ar" if arm == "ar" else "first" if arm in ("first", "both") else "control"
        tail = "ar" if arm == "ar" else "extended" if arm in ("late", "both") else "control"
        checks["previous_first"] &= (probe["calls"][:2] == cold[first]["calls"]
                                    and probe["state"][:2] == cold[first]["state"])
        # The earlier late comparison captured state from 8K inclusive.
        checks["previous_late"] &= (probe["calls"][2:] == continuation[tail]["calls"][2:]
                                   and probe["state"][3:] == continuation[tail]["state"])
    for states in zip(*(probes[a]["state"] for a in ORDER), strict=True):
        checks["logits"] &= len({s["logits"] for s in states}) == 1
        checks["mtp_state"] &= len({s["state_sha256"] for s in states[1:]}) == 1
    return checks


def report(evidence):
    scope = evidence / RUN
    remote = scope/"remote"
    parent = early.report(evidence)
    control = late.report(evidence)
    plan, review, record = release(scope, PLAN, parent["window"])
    check(parent["passed"] and control["verified"] and plan["source"] == BUILD
          and plan["source_plan"] == late.PLAN and plan["timed_plan"] == early.PLAN,
          "wrong predecessor or controls")
    build = evidence/"g01-q2-prompt-split-20261218-r1"
    for folder, pins in ((scope, "source_sha256"), (build, "integrated_sha256")):
        for name, pin in plan["qualification"][pins].items():
            check(Path(name).name == name and sha(folder/name) == pin, "local inputs changed")
    proof = read(scope/"probe-compact.json")
    integrated = read(build/"probe-compact.json")
    asset = plan["assets"]["probe"]
    check(proof["original"] == integrated["original"] and proof["objects"] == integrated["objects"]
          and proof["sha256"] == asset["sha256"] and asset["identity"]["build_id"] == BUILD
          and read(remote/"preflight-probe.stdout") == asset["identity"]
          and sha(scope/"probe-compact.json") == plan["isa_receipt_sha256"]
          and sha256(device_payload(remote/"probe", proof)).hexdigest() == HIP, "wrong HIP payload")
    tokens = read(remote/"tokens.json")
    history = boundary.historical(evidence/ARCHIVE/"sealed.tar.gz", tokens, plan, frontiers=DEPTHS)
    names = [f"probe-{i:02}-{arm}" for i, arm in enumerate(ORDER, 1)]
    check(id_hash(tokens) == control["inputs"] and set(review["trials"]) == set(names)
          and [k["name"] for k in plan["work"]] == ["preflight-probe", *names], "wrong walks")
    probes, matches = {}, {}
    baseline = read(evidence/late.RUN/"remote/probe-02-control-command.json")["env"]
    for k in ("G01_TRIAL32_PANEL", "G01_TRIAL32_HC"):
        check(baseline.pop(k) == "0", "previous opt-in control changed")
    for step, arm in zip(plan["work"][1:], ORDER, strict=True):
        name, argv = step["name"], step["argv"]
        mode = "ar" if arm == "ar" else "mtp"
        check(argv[0] == asset["path"] and argv[4] == plan["model_assets"]["qwen_q2"]["path"]
              and ("--mtp" in argv) == (mode == "mtp"), "wrong model or mode")
        env = read(remote/(name+"-command.json"))["env"]
        check_switches(arm, env, baseline)
        trial = review["trials"][name]
        _, matches[arm] = boundary.walk(remote/(name+".jsonl"), mode, tokens, history[mode], trial,
                                        revision=BUILD, frontiers=DEPTHS)
        lines = (remote/(name+".stderr")).read_text().splitlines()
        observed = boundary.submissions(lines, "ar" if mode == "ar" else "both",
                                         frontiers=DEPTHS, capture_from=2048)
        check(trial["chunks"] == [[n, 0, *c] for n, c in zip(DEPTHS, observed["calls"], strict=True)]
              and trial["parts"] == sum(s["sections"] for s in observed["state"])
              and trial["logits"] == [s["logits"] for s in observed["state"]], "review disagrees")
        probes[arm] = observed
    checks = compare(probes, parent["probes"], control["probes"])
    checks.update(ids=all(ok[0] for group in matches.values() for ok in group),
                  counts=all(ok[1] for group in matches.values() for ok in group))
    return dict(schema=plan["schema"], source=BUILD, window=record, inputs=id_hash(tokens),
                hip_sha256=HIP, probe=asset["sha256"], bench=proof["original"],
                first=early.PLAN, late=late.PLAN, probes=probes, checks=checks, matches=matches,
                verified=all(checks.values()))


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), indent=2, sort_keys=True))
