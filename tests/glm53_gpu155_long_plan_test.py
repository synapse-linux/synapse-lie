#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The .155 long-window runner must retain the canonical physical-ID workload."""

import copy
import importlib.util
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "glm53_gpu155_runner", ROOT / "tools/run-glm53-gpu-155.py")
RUNNER = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(RUNNER)


def long_plan(point):
    capacity, tokens, tokens_sha256 = RUNNER.LONG_POINTS[point]
    run_id = f"glm53-long-{point}-155-test"
    executable = f"run/{run_id}/lossless-head64"
    return {
        "schema": RUNNER.LONG_SCHEMA,
        "host": "192.168.5.155",
        "run_id": run_id,
        "prompt_tokens": point,
        "timeout_seconds": 3900,
        "models": {RUNNER.LONG_MODEL: {field: 1 for field in RUNNER.MODEL_FIELDS}},
        "source": {tokens: tokens_sha256,
                   "tools/run-glm53-gpu-155.py": "frozen-runner-digest"},
        "executable_sha256": RUNNER.LONG_BINARY_SHA256,
        "cpu_limit_celsius": 98,
        "command": [
            executable, "--suite", "core", "--model", RUNNER.LONG_MODEL,
            "--tokens-file", tokens, "--context", str(capacity),
            "--chunk", "2048", "--users", "1", "--tg", "128",
            "--warmups", "0", "--repetitions", "1",
            "--timeout-ms", "3600000", "--kv-cache-ram-mb", "0",
            "--output", f"evidence/{run_id}/bench.jsonl",
        ],
    }


class LongPlanTest(unittest.TestCase):
    def test_both_frozen_points(self):
        for point in RUNNER.LONG_POINTS:
            with self.subTest(point=point):
                plan = long_plan(point)
                self.assertEqual(RUNNER.validate_command(plan).name, "lossless-head64")

    def test_wrong_tokens_capacity_or_timeout_is_rejected(self):
        for field, value in (("--tokens-file", "physical-ids.json"),
                             ("--context", "262271"),
                             ("--timeout-ms", "1")):
            with self.subTest(field=field):
                plan = long_plan(262144)
                plan["command"][plan["command"].index(field) + 1] = value
                with self.assertRaises(AssertionError):
                    RUNNER.validate_command(plan)
        plan = long_plan(262144)
        plan["timeout_seconds"] = 3901
        with self.assertRaises(AssertionError):
            RUNNER.validate_command(plan)

    def test_no_environment_override_or_unpinned_source(self):
        plan = long_plan(131072)
        plan["environment"] = {"HSA_ENABLE_SDMA": "0"}
        with self.assertRaises(AssertionError):
            RUNNER.validate_command(plan)
        plan = long_plan(131072)
        path = next(iter(plan["source"]))
        plan["source"][path] = "pinned-but-different-input"
        with self.assertRaises(AssertionError):
            RUNNER.validate_command(plan)
        plan = long_plan(131072)
        plan["executable_sha256"] = "pinned-but-different-binary"
        with self.assertRaises(AssertionError):
            RUNNER.validate_command(plan)
        plan = long_plan(131072)
        plan["source"].pop("tools/run-glm53-gpu-155.py")
        with self.assertRaises(KeyError):
            RUNNER.validate_command(plan)

    def test_historic_short_plan_stays_accepted(self):
        historic = ROOT / "config/glm53-index-wmma-bound-model16k-155-r2-plan.json"
        plan = json.loads(historic.read_text())
        self.assertEqual(RUNNER.validate_command(plan).name, "synapse-lie-bench")
        bad = copy.deepcopy(plan)
        bad["timeout_seconds"] = 1201
        with self.assertRaises(AssertionError):
            RUNNER.validate_command(bad)


if __name__ == "__main__":
    unittest.main()
