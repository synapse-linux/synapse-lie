#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""The .155 long-window runner must retain the canonical physical-ID workload."""

import copy
import importlib.util
import json
from pathlib import Path
import tempfile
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


def chunk_compare_plan(chunk):
    plan = long_plan(131072)
    run_id = f"glm53-kyojin-chunk-128k-155-test-{chunk}"
    plan.update({
        "schema": RUNNER.CHUNK_COMPARE_SCHEMA,
        "run_id": run_id,
        "chunk_tokens": chunk,
        "executable_sha256": RUNNER.CHUNK_COMPARE_SHA256,
    })
    plan["command"][0] = RUNNER.CHUNK_COMPARE_EXE
    plan["command"][plan["command"].index("--chunk") + 1] = str(chunk)
    plan["command"][-1] = f"evidence/{run_id}/bench.jsonl"
    return plan


def score_tile128k_plan():
    plan = long_plan(131072)
    run_id = "glm53-index-score-tile128k-155-test"
    plan.update({
        "schema": RUNNER.SCORE_TILE128K_SCHEMA,
        "run_id": run_id,
        "chunk_tokens": 2048,
        "executable_sha256": RUNNER.SCORE_TILE128K_SHA256,
    })
    plan["command"][0] = RUNNER.SCORE_TILE128K_EXE
    plan["command"][-1] = f"evidence/{run_id}/bench.jsonl"
    plan["gpu_limit_celsius"] = 102
    return plan


def flat_hc2_alias_plan():
    plan = long_plan(131072)
    run_id = "glm53-flat-hc2-alias-128k-155-test"
    plan.update({
        "schema": RUNNER.FLAT_HC2_ALIAS_SCHEMA,
        "run_id": run_id,
        "chunk_tokens": 2048,
        "executable_sha256": RUNNER.FLAT_HC2_ALIAS_SHA256,
    })
    plan["command"][0] = RUNNER.FLAT_HC2_ALIAS_EXE
    plan["command"][-1] = f"evidence/{run_id}/bench.jsonl"
    plan["gpu_limit_celsius"] = 102
    return plan


class LongPlanTest(unittest.TestCase):
    def test_thermal_reader_collects_cpu_and_all_gpu_inputs(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            cpu = root / "hwmon0"
            gpu = root / "hwmon1"
            unrelated = root / "hwmon2"
            for directory, name in ((cpu, "k10temp"), (gpu, "amdgpu"),
                                    (unrelated, "nvme")):
                directory.mkdir()
                (directory / "name").write_text(name)
            (cpu / "temp1_input").write_text("95750\n")
            (gpu / "temp1_input").write_text("97000\n")
            (gpu / "temp2_input").write_text("98000\n")
            (unrelated / "temp1_input").write_text("50000\n")
            self.assertEqual(RUNNER.read_thermal_sensors(root),
                             ([95.75], [97.0, 98.0]))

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

    def test_256k_profile_is_explicit_and_cannot_change_workload(self):
        plan = long_plan(262144)
        plan['schema'] = RUNNER.PROFILE_SCHEMA
        plan['instrumentation'] = 'rocprofiler-kernel-csv'
        plan['headline_eligible'] = False
        plan['environment'] = RUNNER.profile_environment(plan['run_id'])
        plan['external_source'] = {
            RUNNER.PROFILE_TOOL: 'tool-digest',
            RUNNER.PROFILE_SDK: 'sdk-digest',
        }
        self.assertEqual(RUNNER.validate_command(plan).name, 'lossless-head64')
        for field, value in (('ROCPROF_KERNEL_TRACE', '0'),
                             ('ROCPROF_OUTPUT_PATH', '/tmp/trace')):
            bad = copy.deepcopy(plan)
            bad['environment'][field] = value
            with self.subTest(field=field), self.assertRaises(AssertionError):
                RUNNER.validate_command(bad)
        bad = copy.deepcopy(plan)
        bad['external_source'].pop(RUNNER.PROFILE_SDK)
        with self.assertRaises(AssertionError):
            RUNNER.validate_command(bad)
        bad = copy.deepcopy(plan)
        bad['prompt_tokens'] = 131072
        _, old_file, _ = RUNNER.LONG_POINTS[262144]
        capacity, new_file, new_hash = RUNNER.LONG_POINTS[131072]
        bad['source'].pop(old_file)
        bad['source'][new_file] = new_hash
        bad['command'][bad['command'].index('--tokens-file') + 1] = new_file
        bad['command'][bad['command'].index('--context') + 1] = str(capacity)
        with self.assertRaises(AssertionError):
            RUNNER.validate_command(bad)
        bad = copy.deepcopy(plan)
        bad['command'][bad['command'].index('--chunk') + 1] = '1024'
        with self.assertRaises(AssertionError):
            RUNNER.validate_command(bad)

    def test_dpp_cap256_256k_window_pins_candidate_and_physical_ids(self):
        plan = long_plan(262144)
        plan['schema'] = RUNNER.CANDIDATE_LONG_SCHEMA
        plan['command'][0] = RUNNER.CANDIDATE_LONG_EXE
        plan['executable_sha256'] = RUNNER.CANDIDATE_LONG_SHA256
        self.assertEqual(RUNNER.validate_command(plan).name, 'synapse-lie-bench')
        for change in ('binary', 'binary_hash', 'tokens', 'context',
                       'point', 'environment'):
            bad = copy.deepcopy(plan)
            if change == 'binary':
                bad['command'][0] = 'run/other/lossless-head64'
            elif change == 'binary_hash':
                bad['executable_sha256'] = RUNNER.LONG_BINARY_SHA256
            elif change == 'tokens':
                bad['command'][bad['command'].index('--tokens-file') + 1] = 'other.json'
            elif change == 'context':
                bad['command'][bad['command'].index('--context') + 1] = '262144'
            elif change == 'point':
                bad['prompt_tokens'] = 131072
            else:
                bad['environment'] = {'HSA_ENABLE_SDMA': '0'}
            with self.subTest(change=change), self.assertRaises(AssertionError):
                RUNNER.validate_command(bad)

    def test_score_tile128k_is_exact_single_chunk2048_candidate(self):
        plan = score_tile128k_plan()
        self.assertEqual(RUNNER.validate_command(plan).name, "synapse-lie-bench")
        for change in ("binary", "binary_hash", "point", "chunk", "tokens", "context"):
            bad = copy.deepcopy(plan)
            if change == "binary":
                bad["command"][0] = RUNNER.CHUNK_COMPARE_EXE
            elif change == "binary_hash":
                bad["executable_sha256"] = RUNNER.CHUNK_COMPARE_SHA256
            elif change == "point":
                bad["prompt_tokens"] = 262144
            elif change == "chunk":
                bad["command"][bad["command"].index("--chunk") + 1] = "4096"
                bad["chunk_tokens"] = 4096
            elif change == "tokens":
                bad["command"][bad["command"].index("--tokens-file") + 1] = "other.json"
            elif change == "context":
                bad["command"][bad["command"].index("--context") + 1] = "262272"
            with self.subTest(change=change), self.assertRaises(AssertionError):
                RUNNER.validate_command(bad)

    def test_flat_hc2_alias_is_exact_single_chunk2048_candidate(self):
        plan = flat_hc2_alias_plan()
        self.assertEqual(RUNNER.validate_command(plan).name, "synapse-lie-bench")
        for change in ("binary", "binary_hash", "point", "chunk", "tokens", "context"):
            bad = copy.deepcopy(plan)
            if change == "binary":
                bad["command"][0] = RUNNER.CHUNK_COMPARE_EXE
            elif change == "binary_hash":
                bad["executable_sha256"] = RUNNER.CHUNK_COMPARE_SHA256
            elif change == "point":
                bad["prompt_tokens"] = 262144
            elif change == "chunk":
                bad["command"][bad["command"].index("--chunk") + 1] = "4096"
                bad["chunk_tokens"] = 4096
            elif change == "tokens":
                bad["command"][bad["command"].index("--tokens-file") + 1] = "other.json"
            elif change == "context":
                bad["command"][bad["command"].index("--context") + 1] = "262272"
            with self.subTest(change=change), self.assertRaises(AssertionError):
                RUNNER.validate_command(bad)

    def test_dpp_cap128_both_canonical_points_pin_binary_and_ids(self):
        for point in RUNNER.LONG_POINTS:
            plan = long_plan(point)
            plan['schema'] = RUNNER.CAP128_LONG_SCHEMA
            plan['command'][0] = RUNNER.CAP128_LONG_EXE
            plan['executable_sha256'] = RUNNER.CAP128_LONG_SHA256
            with self.subTest(point=point):
                self.assertEqual(RUNNER.validate_command(plan).name, 'synapse-lie-bench')
            for change in ('binary', 'hash', 'tokens', 'environment'):
                bad = copy.deepcopy(plan)
                if change == 'binary':
                    bad['command'][0] = RUNNER.CANDIDATE_LONG_EXE
                elif change == 'hash':
                    bad['executable_sha256'] = RUNNER.CANDIDATE_LONG_SHA256
                elif change == 'tokens':
                    bad['command'][bad['command'].index('--tokens-file')+1] = 'other.json'
                else:
                    bad['environment'] = {'HSA_ENABLE_SDMA': '0'}
                with self.subTest(point=point, change=change), self.assertRaises(AssertionError):
                    RUNNER.validate_command(bad)

    def test_kyojin_chunk_pair_pins_one_binary_and_canonical_128k_ids(self):
        for chunk in (2048, 4096):
            with self.subTest(chunk=chunk):
                plan = chunk_compare_plan(chunk)
                self.assertEqual(RUNNER.validate_command(plan).name, "synapse-lie-bench")
        for mutate in (
            lambda p: p.update(chunk_tokens=1024),
            lambda p: p.update(prompt_tokens=262144),
            lambda p: p.update(executable_sha256=RUNNER.LONG_BINARY_SHA256),
            lambda p: p["command"].__setitem__(p["command"].index("--tokens-file")+1,"other.json"),
            lambda p: p.update(environment={"HSA_ENABLE_SDMA":"0"}),
        ):
            bad = chunk_compare_plan(4096)
            mutate(bad)
            with self.assertRaises((AssertionError, KeyError)):
                RUNNER.validate_command(bad)

    def test_kyojin_startup_diagnostic_pins_instrumented_binary(self):
        plan = chunk_compare_plan(4096)
        plan['schema'] = RUNNER.CHUNK_STARTUP_DIAGNOSTIC_SCHEMA
        plan['executable_sha256'] = RUNNER.CHUNK_STARTUP_DIAGNOSTIC_SHA256
        self.assertEqual(RUNNER.validate_command(plan).name, 'synapse-lie-bench')
        bad = copy.deepcopy(plan)
        bad['executable_sha256'] = RUNNER.CHUNK_COMPARE_SHA256
        with self.assertRaises(AssertionError):
            RUNNER.validate_command(bad)

    def test_gpu_edge_limit_is_separate_and_bounded(self):
        plan = chunk_compare_plan(4096)
        plan['schema'] = RUNNER.CHUNK_STARTUP_DIAGNOSTIC_SCHEMA
        plan['executable_sha256'] = RUNNER.CHUNK_STARTUP_DIAGNOSTIC_SHA256
        plan['gpu_limit_celsius'] = 102
        self.assertEqual(RUNNER.validate_command(plan).name, 'synapse-lie-bench')
        bad = copy.deepcopy(plan)
        bad['gpu_limit_celsius'] = 106
        with self.assertRaises(AssertionError):
            RUNNER.validate_command(bad)


if __name__ == "__main__":
    unittest.main()
