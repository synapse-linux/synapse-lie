# SPDX-License-Identifier: MIT
"""Local-only integrity checks for the frozen mHC prefill window."""
import hashlib
import json
from pathlib import Path
import re
import subprocess
import unittest


ROOT = Path(__file__).resolve().parents[1]
RUN_ID = "glm53-hc-apply-prefill-core2k-157-20261012-r1"
PLAN_PATH = ROOT / f"config/{RUN_ID}-plan.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def cmake_bools(path):
    found = {}
    for line in path.read_text().splitlines():
        match = re.fullmatch(r"(LIE_GLM53_[^:]+):BOOL=(.*)", line)
        if match:
            found[match.group(1)] = match.group(2)
    return found


class HcApplyPlanValidationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.plan_bytes = PLAN_PATH.read_bytes()
        cls.plan = json.loads(cls.plan_bytes)
        cls.coordination = json.loads(
            (ROOT / cls.plan["coordination_file"]).read_text())

    def test_plan_coordination_and_predecessor_hashes_match(self):
        plan = self.plan
        plan_sha = hashlib.sha256(self.plan_bytes).hexdigest()
        self.assertEqual(plan["run_id"], RUN_ID)
        self.assertEqual(self.coordination["run_id"], RUN_ID)
        self.assertEqual(self.coordination["plan_sha256"], plan_sha)
        self.assertTrue(self.coordination["user_authorization"]["explicit"])
        self.assertEqual(self.coordination["user_authorization"]["basis"],
                         plan["authorization_basis"])
        pred = plan["predecessor"]
        strong = Path(pred["strong_closure_path"])
        self.assertEqual(digest(strong), pred["strong_closure_sha256"])
        self.assertEqual(digest(strong.parent / "manifest.json"),
                         pred["manifest_sha256"])
        self.assertEqual(digest(strong.parent / "release.json"),
                         pred["release_sha256"])
        strong_doc = json.loads(strong.read_text())
        self.assertFalse(strong_doc["future_grant"])
        self.assertTrue(strong_doc["KFD_empty"])
        self.assertTrue(strong_doc["all_original_model_stats_unchanged"])

    def test_only_apply_switch_differs_and_ids_are_distinct(self):
        control = ROOT / "run/glm53-hc-apply-prefill-current-r1/control"
        candidate = ROOT / "run/glm53-hc-apply-prefill-current-r1/candidate"
        left, right = cmake_bools(control / "CMakeCache.txt"), cmake_bools(
            candidate / "CMakeCache.txt")
        self.assertEqual({key: [left.get(key), right.get(key)]
                          for key in sorted(left.keys() | right.keys())
                          if left.get(key) != right.get(key)},
                         {"LIE_GLM53_HC_APPLY_FUSED_PREFILL": ["OFF", "ON"]})
        infos = {}
        for arm, build in (("control", control), ("candidate", candidate)):
            result = subprocess.run([str(build / "synapse-lie-bench"),
                                     "--build-info"], check=True, text=True,
                                    capture_output=True)
            infos[arm] = json.loads(result.stdout)
        self.assertNotEqual(infos["control"]["build_id"],
                            infos["candidate"]["build_id"])
        self.assertIn("-mhc-fused-prefill", infos["control"]["build_id"])
        self.assertNotIn("-mhc-apply-prefill", infos["control"]["build_id"])
        self.assertIn("-mhc-apply-prefill", infos["candidate"]["build_id"])

    def test_binaries_inputs_sources_and_staging_paths_are_pinned(self):
        plan = self.plan
        for name, expected in plan["source_pins"].items():
            self.assertEqual(digest(ROOT / name), expected, name)
        for arm, spec in plan["binaries"].items():
            path = ROOT / spec["path"]
            self.assertEqual(digest(path), spec["sha256"], arm)
            self.assertEqual(path.stat().st_size, spec["bytes"])
        for name, spec in plan["inputs"].items():
            path = ROOT / spec["path"]
            self.assertEqual(digest(path), spec["sha256"], name)
        declared = {value["staged_path"] for value in plan["binaries"].values()}
        self.assertEqual(declared, {"control/synapse-lie-bench",
                                    "candidate/synapse-lie-bench"})
        for command in [*plan["input_preflights"], *plan["commands"]]:
            self.assertIn(command["argv"][0], declared, command["tag"])

    def test_abba_is_phase_separated_without_quality_gate(self):
        plan = self.plan
        self.assertEqual([row["tag"] for row in plan["commands"]],
                         ["control-a", "candidate-a", "candidate-b", "control-b"])
        self.assertEqual(plan["candidate_feature"],
                         "LIE_GLM53_HC_APPLY_FUSED_PREFILL")
        self.assertTrue(plan["no_quality_gate"])
        self.assertFalse(plan["future_grant"])
        self.assertEqual(plan["inputs"]["core2k"]["token_count"], 2048)
        self.assertEqual(plan["inputs"]["core2k"]["sha256"],
                         "85d97306ecce205ae41e25b9898c48cd54e9125c0b782d391928ab29d2f1fff5")

    def test_runner_and_reviewer_are_exactly_pinned(self):
        plan = self.plan
        self.assertEqual(digest(ROOT / plan["runner"]), plan["runner_sha256"])
        self.assertEqual(digest(ROOT / plan["reviewer"]), plan["reviewer_sha256"])
        reviewer = (ROOT / plan["reviewer"]).read_text()
        self.assertIn("quality_gate_used", reviewer)
        self.assertIn("LIE_GLM53_HC_APPLY_FUSED_PREFILL", reviewer)
        self.assertIn("Interpret PP as the causal target", reviewer)


if __name__ == "__main__":
    unittest.main()
