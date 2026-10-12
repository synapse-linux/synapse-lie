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


if __name__ == "__main__":
    unittest.main()
