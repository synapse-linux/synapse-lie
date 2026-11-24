#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Synthetic HOST capsule controls only; never original-source/GPU evidence."""
import array
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools/qualification"))
from qwen_actual_frontier import review


def sha(raw):
    return hashlib.sha256(raw).hexdigest()


class OriginalFrontierReview(unittest.TestCase):
    def setUp(self):
        self.mask = os.umask(0o077)
        self.temp = tempfile.TemporaryDirectory(prefix="lie-original-frontier-HOST-")
        self.root = Path(self.temp.name)
        self.lie = self.root / "lie"
        self.ref = self.root / "reference"
        self.lie.mkdir(mode=0o700)
        self.ref.mkdir(mode=0o700)
        self.actual = self.root / "original.f32"
        self.zeros = array.array("f", [0.0]) * review.VOCABULARY
        self.base = self.zeros.tobytes()
        self.case = sha(b"HOST fixture case, not an actual source")
        self.binding = dict(schema="synapse-lie.original-frontier-row-binding.v1",
            case_sha256=self.case, row_sha256=sha(self.base),
            source_plan_sha256=sha(b"HOST fixture plan, not an admission"),
            source_prefix_sha256=sha(b"HOST fixture prefix, no actual original trace"),
            vocab=review.VOCABULARY, prompt_count=64, output_count=3, position=67,
            context=262144, chunk=2048, terminal_token=17)
        self.actual.write_bytes(self.base)
        self.capsules(self.base, self.base, self.base)

    def tearDown(self):
        self.temp.cleanup()
        os.umask(self.mask)

    def save(self, path, value):
        path.write_text(json.dumps(value) + "\n")

    def capsules(self, local, reference, repeat):
        artifacts = {}
        for name, raw in [("forced-frontier.f32", local),
                          ("independent-forced-frontier.f32", repeat),
                          ("HOST-fixture.json", b'{"HOST_fixture":true}')]:
            (self.lie / name).write_bytes(raw)
            artifacts[name] = dict(bytes=len(raw), sha256=sha(raw))
        self.metadata = dict(HOST_fixture=True, classification="NOT-INFERENCE",
            capture_valid=True, completed_arms=11, interrupted=False,
            case_sha256=self.case, prompt_count=64, forced_prefix_count=3,
            vocab=review.VOCABULARY, context=262144, chunk=2048, seed=42,
            warmup_cycles_limit=0, new_warmup_tokens=0, common_frontier_tokens=67,
            independent_prefix_oracle=dict(rebuilt_without_state_restore=True,
                                          comparison_complete=True), artifacts=artifacts)
        self.save(self.lie / "capture.json", self.metadata)
        (self.ref / "target-logits.f32").write_bytes(reference)
        # These fields exercise a DATA schema. They are not process receipts.
        self.save(self.ref / "result.json", dict(HOST_fixture=True,
            classification="NOT-INFERENCE", status="COMPLETED", actual_exit_code=0,
            CPU_graphs_refused=0, CPU_backends_guarded=1, sampler_or_MTP_predictor_used=False,
            prompt_count=64, forced_prefix_count=3, logits_sha256=sha(reference)))

    def call(self, binding=None, **kwargs):
        args = dict(original_row=self.actual, original_binding=self.binding if binding is None else binding,
                    case_sha256=self.case, prompt_tokens=64, accepted_prefix_tokens=3,
                    terminal_token=17)
        args.update(kwargs)
        return review.review_original_pair(self.lie, self.ref, **args)

    def test_equal_data_never_qualifies_source_or_GPU(self):
        result = self.call()
        self.assertTrue(result["pair_data_valid"])
        self.assertTrue(result["original_vs_fresh_LIE_bit_equal"])
        self.assertEqual(result["original_vs_fresh_LIE"]["different_F32_elements"], 0)
        for key in ("original_source_or_final_inventory_verified_by_helper",
                    "GPU_execution_or_model_identity_verified_by_helper",
                    "original_HTTP_cache_or_RNG_state_resumed",
                    "numerical_equivalence_or_quality_claimed", "raw_row_token_ID_or_RNG_exported"):
            self.assertFalse(result[key])
        self.assertEqual(result["classification"], "OFFLINE-DATA-REVIEW-NOT-INFERENCE")

    def test_changed_element_keeps_direction_and_differences(self):
        local = self.zeros[:]
        independent = self.zeros[:]
        local[9], independent[9] = 1.0, -2.0
        self.capsules(local.tobytes(), independent.tobytes(), local.tobytes())
        result = self.call()
        left = result["original_vs_fresh_LIE"]
        right = result["original_vs_independent"]
        self.assertFalse(result["original_vs_fresh_LIE_bit_equal"])
        self.assertEqual(left["different_F32_elements"], 1)
        self.assertEqual(left["max_abs"], 1.0)
        self.assertAlmostEqual(left["RMS"], math.sqrt(1 / review.VOCABULARY))
        self.assertEqual(left["mean_offset"], -1 / review.VOCABULARY)
        self.assertEqual(right["max_abs"], 2.0)
        self.assertEqual(right["mean_offset"], 2 / review.VOCABULARY)

    def test_offset_is_not_silently_centered_away(self):
        local = array.array("f", [3.0]) * review.VOCABULARY
        self.capsules(local.tobytes(), self.base, local.tobytes())
        result = self.call()["original_vs_fresh_LIE"]
        self.assertEqual(result["RMS"], 3.0)
        self.assertEqual(result["centered_RMS"], 0.0)
        self.assertEqual(result["mean_offset"], -3.0)
        self.assertEqual(result["different_F32_elements"], review.VOCABULARY)

    def test_signed_zero_bits_are_not_numeric_equality(self):
        local = self.zeros[:]
        local[9] = -0.0
        self.capsules(local.tobytes(), self.base, local.tobytes())
        result = self.call()
        self.assertFalse(result["original_vs_fresh_LIE_bit_equal"])
        self.assertEqual(result["original_vs_fresh_LIE"]["different_F32_elements"], 1)
        self.assertEqual(result["original_vs_fresh_LIE"]["RMS"], 0.0)

    def test_fresh_repeat_mismatch_remains_visible(self):
        repeat = self.zeros[:]
        repeat[8] = 1.0
        self.capsules(self.base, self.base, repeat.tobytes())
        result = self.call()
        self.assertFalse(result["fresh_pair"]["fresh_LIE_repeat_bit_equal"])
        self.assertFalse(result["numerical_equivalence_or_quality_claimed"])

    def test_source_binding_refuses_case_geometry_and_fake_authority(self):
        changes = [("case_sha256", "0" * 64), ("vocab", 8), ("prompt_count", 63),
                   ("output_count", 2), ("position", 66), ("terminal_token", 18),
                   ("context", 131072), ("chunk", 1024), ("schema", "unknown"),
                   ("source_plan_sha256", "invalid"), ("source_prefix_sha256", True),
                   ("prompt_count", True), ("source_verified", True)]
        for key, value in changes:
            with self.subTest(key=key):
                binding = dict(self.binding, **{key: value})
                with self.assertRaises(RuntimeError):
                    self.call(binding)

    def test_expected_integers_refuse_booleans(self):
        for key in ("prompt_tokens", "accepted_prefix_tokens", "terminal_token", "context", "chunk"):
            with self.subTest(key=key), self.assertRaises(RuntimeError):
                self.call(**{key: True})

    def test_original_row_sha_size_and_nonfinite_refusals(self):
        self.actual.write_bytes(self.base[:-4])
        with self.assertRaisesRegex(RuntimeError, "original_row_size_invalid"):
            self.call()
        self.actual.write_bytes(self.base)
        with self.assertRaisesRegex(RuntimeError, "original_row_sha256_mismatch"):
            self.call(dict(self.binding, row_sha256="0" * 64))
        for value in (float("nan"), float("inf"), -float("inf")):
            raw = self.zeros[:]
            raw[2] = value
            self.actual.write_bytes(raw.tobytes())
            with self.assertRaisesRegex(RuntimeError, "frontier_row_nonfinite"):
                self.call(dict(self.binding, row_sha256=sha(raw.tobytes())))

    def test_original_privacy_and_link_refusals(self):
        self.actual.chmod(0o644)
        with self.assertRaisesRegex(RuntimeError, "original_private_regular_file_required"):
            self.call()
        self.actual.chmod(0o600)
        self.root.chmod(0o755)
        with self.assertRaisesRegex(RuntimeError, "original_directory_private_required"):
            self.call()
        self.root.chmod(0o700)
        link = self.root / "linked.f32"
        link.symlink_to(self.actual)
        with self.assertRaises(OSError):
            self.call(original_row=link)
        link.unlink()
        os.link(self.actual, link)
        with self.assertRaisesRegex(RuntimeError, "original_private_regular_file_required"):
            self.call()

    def test_case_or_reference_capsule_cannot_be_swapped(self):
        self.metadata["case_sha256"] = "1" * 64
        self.save(self.lie / "capture.json", self.metadata)
        with self.assertRaisesRegex(RuntimeError, "LIE_capsule_frontier_mismatch"):
            self.call()
        self.capsules(self.base, self.base, self.base)
        ref = json.loads((self.ref / "result.json").read_bytes())
        ref["prompt_count"] = 65
        self.save(self.ref / "result.json", ref)
        with self.assertRaisesRegex(RuntimeError, "reference_capsule_frontier_mismatch"):
            self.call()

    def test_changed_metadata_after_pair_review_is_refused(self):
        original = review.review_pair
        def changed(*args, **kwargs):
            result = original(*args, **kwargs)
            self.metadata["HOST_epoch"] = 2
            self.save(self.lie / "capture.json", self.metadata)
            return result
        with mock.patch.object(review, "review_pair", side_effect=changed), self.assertRaisesRegex(
                RuntimeError, "LIE_metadata_changed_after_pair_review"):
            self.call()

    def test_changed_row_after_pair_review_is_refused(self):
        original = review.review_pair
        def changed(*args, **kwargs):
            result = original(*args, **kwargs)
            raw = self.zeros[:]
            raw[4] = 1.0
            (self.lie / "forced-frontier.f32").write_bytes(raw.tobytes())
            return result
        with mock.patch.object(review, "review_pair", side_effect=changed), self.assertRaisesRegex(
                RuntimeError, "frontier_changed_after_pair_review"):
            self.call()


if __name__ == "__main__":
    unittest.main(verbosity=2)
