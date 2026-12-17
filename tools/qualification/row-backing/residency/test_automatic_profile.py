# SPDX-License-Identifier: MIT
"""Counterexamples to accepting a fast walk with a changed history or page band."""
from copy import deepcopy
import hashlib
import json
import unittest

from automatic_profile import observations, paired


def walk():
    points = [dict(depth=i*2048, mapped=i*4096, payload=i*1024,
                   growth_ns=int(i >= 6)) for i in range(1, 11)]
    return dict(points=points, dispatch=[[36, 47]]*10,
                outputs=[dict(output_sha256="a", changed=0, counts_equal=True,
                              counts=[12, 8, 120]) for _ in range(10)],
                resident_before=0, late=dict(missing=0, pp_ns=20, median_other_ns=15, tg_ns=30))


class AutomaticProfile(unittest.TestCase):
    def test_require_matched_bands_and_outputs(self):
        control = walk()
        b = walk()
        b["resident_before"] = 4 << 30
        b["late"].update(missing=10, pp_ns=19, median_other_ns=14)
        self.assertTrue(paired(control, b, 100)["passed"])
        for attr, bad in (("output_sha256", "new"), ("counts", [12, 7, 120])):
            changed = deepcopy(control)
            changed["outputs"][5].update({attr:bad})
            pair = paired(changed, b, 100)
            self.assertTrue(pair["timing_pass"])
            self.assertFalse(pair["comparable"] or pair["passed"])
        for attr, bad in (("missing", 11), ("tg_ns", 31), ("median_other_ns", 15), ("pp_ns", 20)):
            trial = deepcopy(b)
            trial["late"][attr] = bad
            self.assertFalse(paired(control, trial, 100)["passed"])
        b["resident_before"] += 1
        self.assertFalse(paired(control, b, 100)["passed"])
        b["outputs"][3]["changed"] = 1
        with self.assertRaises(ValueError):
            paired(control, b, 100)

    def test_trial_needs_wide_path_and_unchanged_mtp_gates(self):
        ids = list(range(128))
        digest = hashlib.sha256(json.dumps(ids).encode()).hexdigest()
        counts = [12, 8, 120]
        jobs = [dict(output_ids=ids, mtp_drafted_tokens=12, mtp_accepted_tokens=8, decode_calls=120)]*10
        review = [dict(output_sha256=digest, counts=counts, differences=0, counts_equal=True,
                       first_difference=None)]*10
        samples = [[i*2048, 1, 1, 1, 31, 36*int(i < 4), 47*int(i < 4), 48, 0]
                   for i in range(10)]

        def inspect(rows):
            return observations("mtp-trial-b", rows, review, jobs, [counts]*10, [ids]*10)

        self.assertEqual(len(inspect(samples)), 10)
        for i in (0, 4):
            for j in range(9):
                bad = deepcopy(samples)
                bad[i][j] += 1
                with self.assertRaises(ValueError):
                    inspect(bad)
        jobs[-1] = dict(jobs[-1], output_ids=ids[::-1])
        with self.assertRaises(ValueError):
            inspect(samples)
