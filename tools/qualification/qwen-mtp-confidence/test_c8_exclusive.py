# SPDX-License-Identifier: MIT
"""Short-cohort timing checks in addition to the lossless trace validator."""
import json
import unittest

from c8_exclusive import ownership
from intervals import ACQUIRE, PP_BEGIN, PP_END, RELEASE, TG_BEGIN, TG_END
from ple_intervals import report


def fixture():
    events = []
    for job in range(8):
        for kind in (ACQUIRE, PP_BEGIN, PP_END, RELEASE, TG_BEGIN, TG_END):
            events.append([len(events)+1, kind, len(events)*100, 0, 0, [[job, 0, 0, 0]]])
    return events


def encode(events):
    return ["G01_EVENT "+json.dumps(row) for row in events]


class ExclusiveCohort(unittest.TestCase):
    def test_owner_span_includes_both_boundaries(self):
        self.assertEqual(ownership(encode(fixture())), [300]*8)

    def test_never_skip_an_owner_or_its_following_decode(self):
        events = fixture()
        for removed in (0, 1, 2, 3, 5, 47):
            with self.subTest(removed=removed), self.assertRaises(ValueError):
                ownership(encode(events[:removed]+events[removed+1:]))

    def test_no_interleaving_between_acquire_and_release(self):
        for offset in (1, 2, 3):
            events = fixture()
            events.insert(offset, events.pop(4))
            with self.assertRaisesRegex(ValueError, "decode inside"):
                ownership(encode(events))
        events = fixture()
        events[8][5][0][0] = 2
        with self.assertRaisesRegex(ValueError, "another prompt"):
            ownership(encode(events))

    def test_unknown_window_cannot_fall_back_to_a_historical_run(self):
        with self.assertRaisesRegex(ValueError, "unknown replay window"):
            report(None, window="other")
