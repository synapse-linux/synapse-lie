# SPDX-License-Identifier: MIT
"""Synthetic CPU fixtures for the mixed C8 host boundaries."""
import json
import unittest

from phase_cost import FIELDS, PREFIX, by_width, cohort_groups, compare, diagnostic, parse, partition, per_token


def event(**changes):
    data = dict.fromkeys(FIELDS, 0)
    data.update(ordinal=1, users=8, elapsed=100, complete=15, rounds=10, heads=8,
                select=5, restore=8, keep=1, rejected=4, kept=4, completed=8,
                offered=8, accepted=4, target_calls=1, target_ns=60, target_rows=16,
                target_wide=48, target_width=16, catchup_calls=1, catchup_rows=9,
                catchup_ns=12, catchup_width=9, catchup_wide=1)
    data.update(changes)
    return PREFIX+json.dumps(list(data.values()))


class TestPhaseCosts(unittest.TestCase):
    def test_equal_width_uses_emitted_tokens_and_excludes_scalar_arrivals(self):
        a = parse([event(accepted=0, offered=0, rejected=0, kept=0, target_rows=8,
                         target_wide=0, target_width=0, catchup_rows=0, catchup_ns=0,
                         catchup_width=0, catchup_wide=0, catchup_calls=0, restore=0,
                         heads=0, rounds=0)])
        b = parse([event()])
        scalar = dict(b[0], target_calls=0)
        mtp = by_width([scalar, *b])["8"]
        self.assertEqual((mtp["calls"], mtp["emitted"]), (1, 12))
        delta = per_token(by_width(a)["8"], mtp)
        self.assertAlmostEqual(delta["mtp_minus_ar_ns"], 100/12-100/8)
        self.assertAlmostEqual(delta["gap_without_predictor_and_restore_ns"], 70/12-100/8)
        self.assertAlmostEqual(sum(delta["deltas_ns"].values()), delta["mtp_minus_ar_ns"])

    def test_arrival_and_first_fully_batched_group(self):
        events = [dict.fromkeys(FIELDS, 0) for _ in range(8)]
        for i, x in enumerate(events, 1):
            x.update(ordinal=i, users=i, completed=i, elapsed=100)
        events.extend(parse([event(ordinal=1)]))
        events[-1]["ordinal"] = 9
        groups = cohort_groups(events, True)
        self.assertEqual(groups["arrivals"]["user_steps"], 35)
        self.assertEqual(groups["full_batched"]["emitted"], 12)
        with self.assertRaises(ValueError):
            cohort_groups(events, False)
        events[-1]["target_rows"] -= 1
        with self.assertRaises(ValueError):
            cohort_groups(events, True)

    def test_scopes_and_nested_work(self):
        rows = parse([event(), event(ordinal=2)])
        self.assertEqual(partition(rows)["residual_ns"], 6)
        self.assertEqual(partition(rows)["restore_ns"], 16)
        self.assertEqual(partition([])["calls"], 0)

    def test_missing_corrupt_or_unscoped_markers(self):
        for lines in ([], [event(), event()], [event(ordinal=2)], [PREFIX+"[]"],
                      [event(unbound=1)], [event(errors=1)], [event(target_width=17)],
                      [event(catchup_wide=0)], [event(accepted=9)], [event(replayed=1)],
                      [event(users=True)], [event(target_ns=66)]):
            with self.subTest(lines=lines), self.assertRaises(ValueError):
                parse(lines)

    def test_full_workload(self):
        rows = parse([event(ordinal=i+1, accepted=8, rejected=0, kept=8, restore=0)
                      for i in range(64)])
        stats = dict(calls=64, accepted=512, offered=512, decode_ns=6410)
        data = diagnostic(rows, stats, "q4")
        self.assertEqual(data["wide_routes"]["catchup"][0],
                         dict(call=1, width=9, launches=1, target_rows=16))
        self.assertEqual(data["outer_ns"], 10)
        for k in stats:
            with self.subTest(key=k), self.assertRaises(ValueError):
                diagnostic(rows, dict(stats, **{k: 10000}), "q4")

    def test_gap_does_not_subtract_all_completion(self):
        t = partition(parse([event()]))
        a = dict(total=t, outer_ns=1, decode_ns=101)
        b = dict(total=dict(t, target_ns=70), outer_ns=1, decode_ns=111)
        gap = compare(a, b)
        self.assertEqual(gap["gap_less_all_rejected_rollback_ns"], 2)
        self.assertEqual(gap["deltas_ns"]["target_ns"], 10)


if __name__ == "__main__":
    unittest.main()
