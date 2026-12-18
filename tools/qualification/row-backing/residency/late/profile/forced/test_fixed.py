# SPDX-License-Identifier: MIT
import math
import unittest

from forced_review import scores
from paired_report import contrasts
import quota


class FixedReplay(unittest.TestCase):
    def setUp(self):
        self.target = [378] * 128
        self.sha = "a" * 64
        self.rows = [[10240+i, 378, 11, -1, 0, 2, 1 + math.log(2), self.sha] for i in range(128)]

    def test_bad_score_or_continuation(self):
        self.assertEqual(scores(self.rows, self.target, self.sha)["argmax_hits"], 0)
        for column, value in enumerate((10242, 379, 248320, math.nan, -2, 0, 2, "bad")):
            rows = [r[:] for r in self.rows]
            rows[-1][column] = value
            with self.subTest(column=column), self.assertRaises(ValueError):
                scores(rows, self.target, self.sha)
        with self.assertRaises(ValueError):
            scores(self.rows, self.target, "b" * 64)
        with self.assertRaises(ValueError):
            scores(self.rows[:-1], self.target, self.sha)

    def test_one_phase_can_win(self):
        runs = {f"fixed-{arm}-{order}": dict(pp_tps=pp, tg_tps=tg)
                for arm, pp, first, second in (("base", 10, 10, 10), ("trial", 15, 13, 9))
                for order, tg in (("a", first), ("b", second))}
        for winner, other in (("pp", "tg"), ("tg", "pp")):
            change = contrasts(runs)
            self.assertTrue(change[winner]["faster_in_both"])
            self.assertFalse(change[other]["faster_in_both"])
            self.assertGreater(change[other]["trial_median_tps"], change[other]["base_median_tps"])
            runs = {key: dict(pp_tps=r["tg_tps"], tg_tps=r["pp_tps"]) for key, r in runs.items()}

    def test_bound_both_budgets(self):
        keep = dict.fromkeys(quota.KEEP, 1)
        self.assertEqual(quota.export_sizes(dict(keep, bench=73)), (73 + len(keep), len(keep)))
        for files in ({}, dict(keep, bench=quota.ACTIVE),
                      dict(keep, **{"plan.json": quota.RETAINED}), dict(keep, **{"../x": 1})):
            with self.assertRaises(ValueError):
                quota.export_sizes(files)


if __name__ == "__main__":
    unittest.main()
