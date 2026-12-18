# SPDX-License-Identifier: MIT
"""Keep changes to the prompt profile separate from changes to the decode mode."""
import unittest

from profile_join import cross_check


def histories():
    return {(mode, arm, pair): [
        ([11, 198, 11 if arm == "base" and i >= 4 else 1789],
         [0, 0, 128] if mode == "ar" else [76, 57, 71])
        for i in range(10)] for mode in ("ar", "mtp")
        for arm in ("fixed", "trial", "base") for pair in "ab"}


class JoinTests(unittest.TestCase):
    def test_difference_is_zero_based_and_mode_local(self):
        rows = cross_check(histories())
        self.assertIsNone(rows[3]["first_index"])
        self.assertEqual((rows[4]["frontier"], rows[4]["first_index"], rows[4]["first_ids"]),
                         (10240, 2, [11, 1789]))

    def test_reject_partial_or_unmatched_controls(self):
        for changes in (("mtp", "trial", "a"), ("ar", "base", "b")):
            jobs = histories()
            jobs[changes][3][0][-1] += 1
            with self.assertRaises(ValueError):
                cross_check(jobs)
        jobs = histories()
        jobs["ar", "fixed", "b"].pop()
        with self.assertRaises(ValueError):
            cross_check(jobs)

    def test_reject_matched_text_with_altered_verifier_counts(self):
        jobs = histories()
        for pair in "ab":
            jobs["mtp", "trial", pair][4][1][0] += 1
        with self.assertRaises(ValueError):
            cross_check(jobs)
