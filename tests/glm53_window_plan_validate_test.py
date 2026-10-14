# SPDX-License-Identifier: MIT
import importlib.util
import json
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location(
    "glm53_window_plan_validate", ROOT / "tools/glm53-window-plan-validate.py")
MODULE = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(MODULE)
R8_SPEC = importlib.util.spec_from_file_location(
    "glm53_argmax_r8_window", ROOT / "tools/glm53-greedy-argmax-wave-core2k-157-20261012-r8-window.py")
R8 = importlib.util.module_from_spec(R8_SPEC)
R8_SPEC.loader.exec_module(R8)


class WindowPlanValidateTest(unittest.TestCase):
    def test_rejects_r7_control_staging_mismatch(self):
        plan = json.loads((ROOT / "config/glm53-greedy-argmax-wave-core2k-157-20261012-r7-plan.json").read_text())
        with self.assertRaisesRegex(ValueError, "control-a.*parent/synapse-lie-bench"):
            MODULE.validate_plan(plan)

    def test_accepts_plan_when_all_commands_use_declared_paths(self):
        plan = {
            "binaries": {
                "control": {"staged_path": "control/synapse-lie-bench"},
                "candidate": {"staged_path": "candidate/synapse-lie-bench"},
            },
            "input_preflights": [
                {"tag": "control-preflight", "argv": ["control/synapse-lie-bench", "--build-info"]},
                {"tag": "candidate-preflight", "argv": ["candidate/synapse-lie-bench", "--build-info"]},
            ],
            "commands": [
                {"tag": "control-a", "argv": ["control/synapse-lie-bench", "--suite", "core"]},
                {"tag": "candidate-a", "argv": ["candidate/synapse-lie-bench", "--suite", "core"]},
            ],
        }
        self.assertTrue(MODULE.validate_plan(plan))

    def test_rejects_parent_traversal(self):
        plan = {
            "binaries": {"control": {"staged_path": "../control/bench"}},
            "input_preflights": [],
            "commands": [{"argv": ["../control/bench"]}],
        }
        with self.assertRaisesRegex(ValueError, "unsafe staged_path"):
            MODULE.validate_plan(plan)

    def test_counter_profiler_requires_staged_target(self):
        plan = {
            "schema": "synapse-lie.glm53-counter-calibration-plan.v1",
            "binaries": {"probe": {"staged_path": "candidate/glm53-counter-probe"}},
            "input_preflights": [{"argv": ["candidate/glm53-counter-probe", "--build-info"]}],
            "commands": [{"tag": "valu-base", "argv": [
                "/opt/rocm/bin/rocprofv3", "--pmc", "SQ_INSTS_VALU", "--",
                "candidate/glm53-counter-probe", "base"]}],
        }
        self.assertTrue(MODULE.validate_plan(plan))
        plan["commands"][0]["argv"][-2] = "other/glm53-counter-probe"
        with self.assertRaisesRegex(ValueError, "profiler target must be a staged executable"):
            MODULE.validate_plan(plan)
        plan["commands"][0]["argv"][-2] = "candidate/glm53-counter-probe"
        plan["commands"][0]["argv"][0] = "/tmp/rocprofv3"
        with self.assertRaisesRegex(ValueError, "is not any declared staged_path"):
            MODULE.validate_plan(plan)

    def test_phase_e_http_probe_must_be_declared_staged_script(self):
        plan = {
            "schema": "synapse-lie.glm53-phase-e-integrated.v1",
            "binaries": {"bench": {"staged_path": "candidate/synapse-lie-bench"}},
            "inputs": {"http_probe": {"staged_path": "candidate/http-probe.py"}},
            "input_preflights": [{"argv": ["candidate/synapse-lie-bench", "--build-info"]}],
            "commands": [{"tag": "http-c1", "argv": ["python3", "-B", "candidate/http-probe.py"]}],
        }
        self.assertTrue(MODULE.validate_plan(plan))
        plan["commands"][0]["argv"][2] = "candidate/other.py"
        with self.assertRaisesRegex(ValueError, "declared staged script"):
            MODULE.validate_plan(plan)

    def test_r8_rejects_unstaged_control_before_remote_admission(self):
        plan = {
            "binaries": {
                "control": {"staged_path": "parent/synapse-lie-bench"},
                "candidate": {"staged_path": "candidate/synapse-lie-bench"},
            },
            "input_preflights": [
                {"tag": "preflight-control", "argv": ["parent/synapse-lie-bench", "--build-info"]},
            ],
            "commands": [
                {"tag": "control-a", "argv": ["control/synapse-lie-bench", "--suite", "core"]},
            ],
        }
        with self.assertRaises(AssertionError):
            R8.validate_staged_executables(plan)

    def test_r8_checks_path_map_before_any_lease_open(self):
        source = (ROOT / "tools/glm53-greedy-argmax-wave-core2k-157-20261012-r8-window.py").read_text()
        remote_body = source.split("def remote():", 1)[1].split("def local():", 1)[0]
        self.assertLess(remote_body.index("validate_staged_executables(plan)"),
                        remote_body.index("os.open(path, os.O_RDWR | os.O_NOFOLLOW)"))


if __name__ == "__main__":
    unittest.main()
