# SPDX-License-Identifier: MIT
"""Counterexamples for the full-allocation bitmap comparison."""
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory

import c1_bitmap as trial
import c1_bitmap_auto as automatic

REJECT = (ValueError, AssertionError)


def pairs(pp=103.0):
    return [dict(control=[dict(pp=100., tg=100.) for _ in range(4)],
                 current=[dict(pp=pp, tg=100.) for _ in range(4)]) for _ in range(4)]


def launch(name, width=2048):
    return dict(Kernel_Name=f"qwen::{name}(float*)", Grid_Size_X=width, Grid_Size_Y=2048,
                Grid_Size_Z=1, Workgroup_Size_X=256, Workgroup_Size_Y=1, Workgroup_Size_Z=1,
                VGPR_Count=128, Scratch_Size=0, LDS_Block_Size=16896, Start_Timestamp=2, End_Timestamp=5)


class ReleaseBitmap(unittest.TestCase):
    def test_exact_review_inventory_for_automatic_selection(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"remote").mkdir()
            for name in ("submit.py", "window.py", "offline-review.json", "remote/review.stdout"):
                (root/name).write_bytes(b"fixture")
            digest = trial.sha(root/"submit.py")
            plan = dict(runner_sha256=digest, submit_sha256=digest)
            sealed = dict(route=True, exact=True, runs=list(range(16)), traces=list(range(6)))
            trial.verify_review(root, plan, sealed, traces=6)
            with self.assertRaises(REJECT):
                trial.verify_review(root, plan, sealed)
            (root/"offline-review.json").write_bytes(b"altered")
            with self.assertRaises(REJECT):
                trial.verify_review(root, plan, sealed, traces=6)

    def test_automatic_launch_sequence_and_count(self):
        expected = [dict(normalized="dense", launches=12), dict(normalized="sparse", launches=12)]
        automatic.compare_profiles(deepcopy(expected), expected)
        for field, value in (("normalized", "other"), ("launches", 11)):
            changed = deepcopy(expected)
            changed[1][field] = value
            with self.assertRaises(REJECT):
                automatic.compare_profiles(changed, expected)
        with self.assertRaises(ValueError):
            automatic.compare_profiles(expected[:-1], expected)

    def test_control_cell_and_sparse_requirements(self):
        same = pairs(100.)
        self.assertTrue(trial.verdict(same, 0)["timing_pass"])
        for i in range(1, 4):
            self.assertFalse(trial.verdict(same, i)["timing_pass"])
            self.assertTrue(trial.verdict(pairs(), i)["timing_pass"])
        self.assertFalse(trial.verdict(pairs(98.), 0)["timing_pass"])

    def test_wins_and_outliers(self):
        runs = pairs()
        runs[0]["current"][2]["pp"] = 97.01
        self.assertTrue(trial.verdict(runs, 2)["timing_pass"])
        runs[0]["current"][2]["pp"] = 96.99
        self.assertFalse(trial.verdict(runs, 2)["timing_pass"])
        runs[0]["current"][2]["pp"] = runs[1]["current"][2]["pp"] = 100.
        self.assertFalse(trial.verdict(runs, 2)["timing_pass"])
        runs[1]["current"][1]["tg"] = 97.
        self.assertFalse(trial.verdict(runs, 1)["timing_pass"])

    def test_signature_replaces_only_the_named_sparse_symbol(self):
        sigs = []
        for i, arm in enumerate(trial.base.ARMS):
            rows = [launch(trial.LEAVES[i]) for _ in range(12)] + [launch("RmsNormKernel")]
            witness = dict(bitmap=i*12, original=12-i*12, quad=0, launches=13)
            sigs.append(trial.normalized(rows, "ar", arm, 1, witness))
            rows[-1]["Grid_Size_X"] = 4096
            self.assertNotEqual(sigs[-1], trial.normalized(rows, "ar", arm, 1, witness))
            rows[0]["Scratch_Size"] = 8
            with self.assertRaises(REJECT):
                trial.normalized(rows, "ar", arm, 1, witness)
        self.assertEqual(*sigs)

    def test_dense_guard_and_scope(self):
        rows = [launch(trial.DENSE[0], 1536) for _ in range(12)]
        witness = dict(bitmap=0, original=0, quad=12, launches=12)
        trial.normalized(rows, "ar", "current", 0, witness)
        with self.assertRaises(REJECT):
            trial.normalized(rows, "mtp", "current", 0, witness)
        rows[1]["Kernel_Name"] = launch(trial.LEAVES[1])["Kernel_Name"]
        with self.assertRaises(REJECT):
            trial.normalized(rows, "ar", "current", 0, witness)

    def test_q2_mtp_keeps_its_own_quad_entry(self):
        rows = [launch(trial.Q2_DENSE[1], 1536) for _ in range(12)]
        witness = dict(bitmap=0, original=0, quad=12, launches=12)
        for arm in trial.base.ARMS:
            trial.normalized(rows, "mtp", arm, 0, witness, "q2")
            for mode, model in (("mtp", "q4"), ("ar", "q2")):
                with self.assertRaises(REJECT):
                    trial.normalized(rows, mode, arm, 0, witness, model)
        with self.assertRaises(REJECT):
            trial.normalized(rows, "mtp", "current", 1, witness, "q2")

    def test_q2_packing_and_experts_are_separate(self):
        rows = [launch(k) for k in ("PackQ2ScaledWaveRowsKernel", "RoutedIq2FeatureWideKernel",
                                    "RoutedQ2HalfStorageKernel", "RoutedIq2FixedBoundsKernel")]
        groups = trial.stages(rows, 20)["stages"]
        self.assertEqual({k: v["calls"] for k, v in groups.items()},
                         {"Expert packing": 1, "Expert gate/up": 2, "Expert down": 1})

    def test_time_conservation_and_classification(self):
        rows = [launch(trial.LEAVES[0]), launch("PoolBlocksKernel")]
        a = trial.stages(rows, 20)
        rows[0] = launch(trial.LEAVES[1])
        rows[0]["End_Timestamp"] -= 1
        b = trial.stages(rows, 21)
        delta = trial.difference(a, b)
        self.assertEqual((delta["attention_ns"], delta["rest_ns"], delta["gaps_ns"]), (-1, 0, 2))
        bad = deepcopy(a)
        bad["stages"]["Attention"]["ns"] += 1
        with self.assertRaises(REJECT):
            trial.difference(bad, b)
        with self.assertRaises(REJECT):
            trial.stages([launch("Unidentified")], 20)


if __name__ == "__main__":
    unittest.main()
