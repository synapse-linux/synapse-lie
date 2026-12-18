# SPDX-License-Identifier: MIT
"""Counterexamples for the two ordered cold handoff pairs."""
import unittest

from c1_ple_hold import ORDER, during_hold, evaluate
from primary_hint.timeline import PART

RULE = dict(pairs=2, immediate_wait_inner_mib_min=128, hold_setup_inner_mib_min=128,
            hold_wait_outer_mib_max=32, wait_delta_ns_min=10**9)


class HandoffTest(unittest.TestCase):
    def setUp(self):
        self.rows = {k: dict(setup_inner=None, wait_ns=2*10**9, wait_inner=128*2048,
                             wait_outer=256*2048) if k.startswith('immediate') else
                     dict(setup_inner=128*2048, wait_ns=10**9, wait_inner=0, wait_outer=32*2048)
                     for k in ORDER}

    def test_both_orders_and_every_bound(self):
        self.assertTrue(evaluate(self.rows, RULE)['reproduced'])
        for arm, field, delta in [('immediate', 'wait_inner', -1), ('hold', 'wait_outer', 1),
                                  ('hold', 'setup_inner', -1), ('hold', 'wait_ns', 1)]:
            row = self.rows[arm+'-b']
            row[field] += delta
            self.assertFalse(evaluate(self.rows, RULE)['reproduced'])
            row[field] -= delta
        with self.assertRaises(ValueError):
            evaluate(dict(reversed(list(self.rows.items()))), RULE)

    def test_hold_counts_only_whole_samples(self):
        stop = 37*10**9 + 10
        samples = [dict(start_ns=a, end_ns=b, block={PART:dict(write_sectors=n)})
                   for a, b, n in [(1, 11, 0), (12, 14, 80), (stop-6, stop-5, 120),
                                   (stop-1, stop+2, 900)]]
        self.assertEqual(during_hold(samples, 10, stop, True, 37), 40)
        self.assertIsNone(during_hold(samples, 10, 10, False, 37))
        for bad in [samples[:2], samples[::-1]]:
            with self.assertRaises(ValueError):
                during_hold(bad, 10, stop, True, 37)
        for early, delayed in [(stop-1, True), (stop, False)]:
            with self.assertRaises(ValueError):
                during_hold(samples, 10, early, delayed, 37)


if __name__ == '__main__':
    unittest.main()
