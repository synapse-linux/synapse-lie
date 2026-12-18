#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Observe Q2 prompt submissions, typed sections and logits beyond 12K. No speed estimates."""
from hashlib import sha256
import json
from pathlib import Path
import sys

from c1_attention import release
from c1_factored_walk import ARCHIVE
from c1_hc_quality import device_payload
import c1_q2_auto_time as timing
import c1_q2_boundary as boundary
import c1_q2_boundary_default as selection
from c8_retained import id_hash
from report import check, read, sha

PLAN = "fe03d02d1620aed520f7a057452f33c207574da7e5567abae4b2e7fef522ee06"
RUN = "g01-q2-32k-route-20261218-r1"
DEPTHS = tuple(range(2048, 32769, 2048))
ORDER = ("ar", "control", "extended")


def compare(probes, prior):
    """Keep actual dispatch separate from results. AR has no predictor sections."""
    check(set(probes) == set(ORDER), "missing route")
    checks = dict(through_12k=True, ar=True, control=True, extended=True, mtp_state=True, logits=True)
    for arm, probe in probes.items():
        check(len(probe["calls"]) == 16 and len(probe["state"]) == 13, "incomplete probe")
        early = prior["ar" if arm == "ar" else "both"]
        checks["through_12k"] &= probe["calls"][:6] == early["calls"] and probe["state"][:3] == early["state"]
        expected = [0, 46, 0, 0] if arm == "control" else [36, 0, 46, 46]
        checks[arm] = all(c == expected for c in probe["calls"][6:])
    for ar, control, trial in zip(*(probes[k]["state"] for k in ORDER), strict=True):
        check(ar["sections"] == 128 and control["sections"] == trial["sections"] == 135, "section count")
        checks["mtp_state"] &= control["state_sha256"] == trial["state_sha256"]
        checks["logits"] &= ar["logits"] == control["logits"] == trial["logits"]
    return checks


def report(evidence):
    scope = evidence / RUN
    remote = scope/"remote"
    last = timing.report(evidence)
    probe = selection.report(evidence)
    plan, review, record = release(scope, PLAN, last["window"])
    asset = plan["assets"]["probe"]
    check(plan["previous_probe_plan"] == last["state_plan"] == selection.PLAN
          and plan["source_plan"] == plan["timed_plan"] == timing.PLAN
          and last["checks"]["ids"] and last["checks"]["counts"]
          and plan["source"] == asset["identity"]["build_id"] == selection.BUILD
          and plan["orders"] == [" ".join(ORDER)] and len(plan["work"]) == 4
          and plan["work"][0]["name"] == "preflight-probe", "wrong predecessor or base")
    for filename, pin in plan["qualification"]["source_sha256"].items():
        check(sha(scope/filename) == pin, "private relink inputs changed")
    old, rebuilt, original = (scope/"host.log").read_text().splitlines()[0].split()
    check(old == rebuilt == (scope/"object.sha").read_text() and old != sha(scope/"executor.cpp.o"),
          "host control mismatch")
    # The retained diff changes just two late-chunk predicates and their opt-in switches.
    check(original == "0e81ed109a4b65c643dffb4812062f9b9045dab283c0a021aeca62b420c57787"
          and sha(scope/"executor.cpp") == "4bb723e43ba99e7f206c8914f8b5708106bcf8d5830765802d30382934ad96f6",
          "unexpected executor revision")
    proof = read(scope/"probe-compact.json")
    hip = sha256(device_payload(remote/"probe", proof)).hexdigest()
    check(hip == last["hip_sha256"] and proof["sha256"] == asset["sha256"] != probe["binary"]
          and sha(scope/"probe-compact.json") == plan["isa_receipt_sha256"], "device identity")
    tokens = read(remote/"tokens.json")
    history = boundary.historical(evidence/ARCHIVE/"sealed.tar.gz", tokens, plan, frontiers=DEPTHS)
    trials = review["trials"]
    check(len(trials) == 3 and id_hash(tokens[:12288]) == last["inputs"], "changed walks")
    probes, parity = {}, {}
    for i, (step, arm) in enumerate(zip(plan["work"][1:], ORDER, strict=True), 1):
        name = f"probe-{i:02}-{arm}"
        check(step["name"] == name and step["argv"][0] == asset["path"]
              and step["argv"][4] == plan["model_assets"]["qwen_q2"]["path"], "unplanned probe")
        env = read(remote/(name+"-command.json"))["env"]
        expected = {"G01_TRIAL32_"+k: str(int(arm == "extended")) for k in ("PANEL", "HC")}
        check(env == dict(PATH="/usr/bin:/bin", LANG="C", LC_ALL="C", LD_LIBRARY_PATH="/opt/rocm/lib",
                          **step["env"]) and expected.items() <= env.items(), "different switches")
        selection.switches({k: v for k, v in env.items() if k not in expected}, "ar" if arm == "ar" else "default")
        mode = "ar" if arm == "ar" else "mtp"
        trial = trials[name]
        _, parity[arm] = boundary.walk(remote/(name+".jsonl"), mode, tokens, history[mode], trial,
                                       revision=selection.BUILD, frontiers=DEPTHS)
        lines = (remote/(name+".stderr")).read_text().splitlines()
        observed = boundary.submissions(lines, "ar" if arm == "ar" else "both", frontiers=DEPTHS)
        probes[arm] = observed
        check(trial["chunks"] == [[n, 0, *c] for n, c in zip(DEPTHS, observed["calls"], strict=True)]
              and trial["logits"] == [r["logits"] for r in observed["state"]]
              and trial["parts"] == sum(r["sections"] for r in observed["state"]), "independent review")
    checks = compare(probes, probe["probes"])
    checks.update(ids=all(ok[0] for group in parity.values() for ok in group),
                  counts=all(ok[1] for group in parity.values() for ok in group))
    return dict(schema=plan["schema"], source=selection.BUILD, relink=True, window=record,
                parent=timing.PLAN, binary=asset["sha256"], hip_sha256=hip, inputs=id_hash(tokens),
                original_source_sha256=original, trial_source_sha256=sha(scope/"executor.cpp"),
                executor_control=old, executor_trial=sha(scope/"executor.cpp.o"),
                checks=checks, probes=probes, matches=parity, verified=all(checks.values()))


if __name__ == "__main__":
    print(json.dumps(report(Path(sys.argv[1])), sort_keys=True, indent=2))
