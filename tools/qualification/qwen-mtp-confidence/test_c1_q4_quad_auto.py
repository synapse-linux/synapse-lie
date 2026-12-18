# SPDX-License-Identifier: MIT
import unittest

from c1_q4_quad_auto import SWITCH, automatic_work


class AutomaticQ4(unittest.TestCase):
    def setUp(self):
        self.plan = [dict(name='preflight-bench'), dict(name='timing-q4-ar-control-b', env={'keep':'1'}),
                     dict(name='timing-q4-ar-quad-b', env={'keep':'1', SWITCH:'1'}),
                     dict(name='trace-q4-ar-short', env={})]

    def test_only_a_has_the_opt_out(self):
        _, a, b, short = automatic_work(self.plan)
        self.assertEqual(a['env'], {'keep':'1', SWITCH:'0'})
        self.assertEqual(b['env'], {'keep':'1'})
        self.assertEqual(short['env'], {})
        self.assertEqual(self.plan[2]['env'][SWITCH], '1')

    def test_reject_contaminated_origin(self):
        for i, bad in ((1, '0'), (2, '0'), (3, '1')):
            with self.subTest(i=i):
                plan = self.plan.copy()
                plan[i] = dict(plan[i], env={SWITCH: bad})
                with self.assertRaises(ValueError):
                    automatic_work(plan)
