#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Exercise the plan-bound owner declaration gate without SSH or GPU access."""

import importlib.util
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PLAN_PATH = ROOT / "config/glm53-kyojin-decode-composite-core2k-157-20261011-r1-plan.json"
COORD_PATH = ROOT / "config/glm53-kyojin-decode-composite-core2k-157-20261011-r1-coordination.json"
RUNNER_PATH = ROOT / "tools/glm53-kyojin-decode-composite-core2k-157-20261011-r1-window.py"


def rejected(plan, coordination, plan_sha):
    try:
        RUNNER.validate_coordination(plan, coordination, plan_sha)
    except (AssertionError, KeyError, TypeError):
        return True
    return False


def main():
    global RUNNER
    spec = importlib.util.spec_from_file_location("glm53_window_runner", RUNNER_PATH)
    RUNNER = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(RUNNER)
    plan = json.loads(PLAN_PATH.read_text())
    coordination = json.loads(COORD_PATH.read_text())
    plan_sha = RUNNER.sha(PLAN_PATH.read_bytes())

    assert rejected(plan, coordination, plan_sha), "empty declarations must block staging"
    valid = {
        "plan_sha256": plan_sha,
        "user_authorization": {
            "explicit": True,
            "run_id": plan["run_id"],
            "plan_sha256": plan_sha,
        },
        "declarations": [
            {"thread": thread,
             "text": f"EXACT NON USE for {plan['run_id']} plan SHA256 {plan_sha}"}
            for thread in plan["peer_threads"]
        ],
    }
    RUNNER.validate_coordination(plan, valid, plan_sha)
    wrong_plan = json.loads(json.dumps(valid))
    wrong_plan["declarations"][0]["text"] = wrong_plan["declarations"][0]["text"].replace(plan_sha, "0" * 64)
    assert rejected(plan, wrong_plan, plan_sha), "a declaration for another plan must block staging"
    duplicate = json.loads(json.dumps(valid))
    duplicate["declarations"][0]["thread"] = duplicate["declarations"][1]["thread"]
    assert rejected(plan, duplicate, plan_sha), "duplicate owner threads must block staging"
    try:
        RUNNER.local()
    except AssertionError:
        pass
    else:
        raise AssertionError("local runner must refuse SSH while peer declarations are absent")
    local_evidence = ROOT / "evidence" / plan["run_id"]
    assert not local_evidence.exists(), "blocked local coordination must not create run evidence or stage"
    print("coordination gate: missing, stale-hash and duplicate-owner cases rejected; exact declarations accepted; local runner blocked before SSH")


if __name__ == "__main__":
    main()
