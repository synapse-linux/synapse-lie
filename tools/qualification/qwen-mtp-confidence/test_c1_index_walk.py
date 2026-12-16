# SPDX-License-Identifier: MIT
import unittest

import c1_index_walk as walk


def sample(pp=100.0, tg=100.0):
    return [{"pp": pp, "tg": tg} for _ in range(4)]


class StorageWalk(unittest.TestCase):
    def setUp(self):
        self.pairs = [dict(control=sample(), current=sample()) for _ in range(4)]
        self.sealed = dict(pp=[0.0]*4, tg=[0.0]*4, passed=True)

    def test_equal_rate_allowed_even_at_first_ar_frontier(self):
        for i in range(4):
            self.assertTrue(walk.point(self.pairs, i, self.sealed)["timing_pass"])

    def test_single_loss_is_visible(self):
        for key, value in (("pp", 96), ("tg", 97)):
            with self.subTest(metric=key):
                self.pairs[-1]["current"][2][key] = value
                self.sealed[key][-1] = 100*(value/100-1)
                self.sealed["passed"] = False
                p = walk.point(self.pairs, 2, self.sealed)
                self.assertEqual(p[key]["median_pct"], 0)
                self.assertFalse(p["timing_pass"])
                self.pairs[-1]["current"][2][key] = 100
                self.sealed[key][-1] = 0

    def test_small_repeated_loss_fails_median(self):
        for pair in self.pairs:
            pair["current"][1]["pp"] = 98.5
        self.sealed.update(pp=[100*(98.5/100-1)]*4, passed=False)
        self.assertFalse(walk.point(self.pairs, 1, self.sealed)["timing_pass"])

    def test_disagreeing_sealed_result_fails_replay(self):
        self.sealed["passed"] = False
        with self.assertRaises((ValueError, AssertionError)):
            walk.point(self.pairs, 0, self.sealed)

    def test_full_rate_uses_sum_of_clocks(self):
        self.pairs[1]["current"][2]["pp"] = 25
        row = walk.contrast(self.pairs)
        self.assertAlmostEqual(row["current"][1], 400/7)
        self.assertAlmostEqual(row["paired_pct"][1], 100*(4/7-1))

    def test_keep_panel_choices_and_reject_alternate_storage(self):
        rows = ['LIE_QWEN_ROW_STORAGE status=2 selected=0 reused=0 bytes=0 copy_ns=0',
                'LIE_HC_DOWN_TILE12 {"state":"native","reason":"request_mode"}',
                'LIE_HC_UP_TILE12 {"state":"ready","slots":97,"preparation_ns":45}']
        expected = walk.bindings(rows)
        rows[-1] = rows[-1].replace("45", "46")
        self.assertEqual(expected, walk.bindings(rows))
        rows[-1] = rows[-1].replace("97", "96")
        self.assertNotEqual(expected, walk.bindings(rows))
        rows[0] = rows[0].replace("selected=0", "selected=1")
        with self.assertRaises((ValueError, AssertionError)):
            walk.bindings(rows)


if __name__ == "__main__":
    unittest.main()
