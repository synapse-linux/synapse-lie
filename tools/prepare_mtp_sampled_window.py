#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Prepare one frozen sampled MTP diagnostic from the closed greedy window."""
import copy
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = ROOT / "evidence/refactor-e09-v-mtp-corpus-20261018"
SOURCE = BASE / "r19"
TARGET = BASE / "r20"
LABEL = "lie-refactor-mtp-sampled-ds4serial-20261018-r20"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path, value):
    path.write_text(json.dumps(value, sort_keys=True, indent=2) + "\n")


def main():
    TARGET.mkdir(exist_ok=False)
    for name in ("launch-window.py", "window-runner.py", "external-check.py",
                 "tokens.json"):
        (TARGET / name).write_bytes((SOURCE / name).read_bytes())
    (TARGET / "core-case.py").write_text(
        (SOURCE / "core-case.py").read_text()
        .replace("greedy core request", "sampled core request")
        .replace("'--kv-cache-ram-mb','0']",
                 "'--kv-cache-ram-mb','0','--temperature','0.8','--seed','42']"))
    (TARGET / "review.py").write_text(
        (SOURCE / "review.py").read_text()
        .replace("    assert rows[-1]", "    assert identity['generation']['temperature']==0.8\n"
                 "    assert identity['generation']['seed']==42\n"
                 "    assert rows[-1]")
        .replace("'passed':repeat_equal and cases[0]['ids']==cases[1]['ids']",
                 "'passed':repeat_equal")
        .replace("raise SystemExit(0 if report['passed'] else 1)",
                 "raise SystemExit(0 if repeat_equal else 1)"))
    runner = TARGET / "window-runner.py"
    runner.write_text(runner.read_text()
        .replace("synapse-lie.core-mtp-greedy-ds4serial.v1",
                 "synapse-lie.core-mtp-sampled-ds4serial.v1")
        .replace("lie-refactor-mtp-greedy-ds4serial-",
                 "lie-refactor-mtp-sampled-ds4serial-"))
    check = TARGET / "external-check.py"
    check.write_text(check.read_text().replace(
        "lie-refactor-mtp-greedy-ds4serial-20261018-r19", LABEL))
    previous = json.loads((SOURCE / "window-plan.json").read_text())
    plan = copy.deepcopy(previous)
    plan["schema"] = "synapse-lie.core-mtp-sampled-ds4serial.v1"
    plan["label"] = LABEL
    plan["performance_assessed"] = (
        "Sampled DS4 single-draft cycle diagnostic with timing; no quality or performance promotion.")
    plan["scope_limits"] = (
        "Four original Qwen Q2 sampled core requests AR/MTP/MTP/AR at "
        "physical2K/context4096/chunk2048/TG128/cache0/temperature0.8/seed42. "
        "MTP enables DS4 point-mass proposal, eager residual replay and exact serial "
        "target verification. No model hash/conversion/remote build/install/tuning/foreign cleanup.")
    plan["previous_registry_event"] = json.loads(
        (SOURCE / "external-check.json").read_text())["registry_tail"]
    plan["previous_registry_sha256"] = (
        "16df28480498fdf9c6a2c5ab97de5eaea39849e3abb7bfeee2592c4328039f4b")
    plan["local_inputs"] = {
        name: str(path.relative_to(ROOT))
        for name, path in {
            "core-case.py": TARGET / "core-case.py",
            "qwen-bench": ROOT / "build/ref-e09-mtp-ds4-serialcycle-product-r14-20261018/synapse-lie-bench",
            "review.py": TARGET / "review.py",
            "tokens.json": TARGET / "tokens.json",
        }.items()
    }
    plan["staged_sha256"] = {
        name: digest(ROOT / rel) for name, rel in plan["local_inputs"].items()
    }
    plan["runner_source_sha256"] = digest(runner)
    plan["launcher_sha256"] = digest(TARGET / "launch-window.py")
    write_json(TARGET / "window-plan.json", plan)
    print("plan_sha256", digest(TARGET / "window-plan.json"))


if __name__ == "__main__":
    main()
