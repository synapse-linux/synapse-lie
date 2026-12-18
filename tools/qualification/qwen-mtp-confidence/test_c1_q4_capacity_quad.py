# SPDX-License-Identifier: MIT
import copy
import unittest

from c1_q4_capacity_quad import expected_work, preparation, unmatched


class Q4Control(unittest.TestCase):
    def test_capacity_delta_matches_before_grouping(self):
        x = ('void q::A<true>(int)', (256, 1))
        y = ('void q::A<false>(int)', (256, 1))
        z = ('q::B(float)', 32, 4)
        self.assertEqual(unmatched([x, x, z], [y, x, (z[0], 32, 8)]), {'A': 1, 'B': 1})
        self.assertEqual(unmatched([x, z], [z, x]), {})

    def setUp(self):
        names = ['preflight-bench'] + [f'timing-q4-ar-{n}' for n in range(8)]
        names += ['trace-q4-ar-control', 'trace-q4-ar-quad']
        self.plan = dict(label='earlier-build', work=[
            dict(name=n, argv=['earlier-build/bench', '--ctx-alloc', '262273',
                               '--rope-scaling', 'yarn2', '--output', 'earlier-build/'+n+'.jsonl'],
                 env={}) for n in names])
        self.p = dict(available=True, timing_valid=True, tickets=0, io_outstanding=0,
                      submitted=1, bound=1, consumed=1, discarded=0, io_failures=0,
                      cache_hits=0, prepared_bytes=20971520, consumed_bytes=20971520,
                      read_calls=32055, read_bytes=10257600, observed_wait_ns=100)

    def test_short_keeps_yarn2_and_distinct_output_path(self):
        prior = copy.deepcopy(self.plan)
        work = expected_work(self.plan, 'current')
        self.assertEqual(self.plan, prior)
        self.assertEqual(work[-1]['argv'], ['current/bench', '--ctx-alloc', '4096',
                                            '--rope-scaling', 'yarn2', '--output',
                                            'current/trace-q4-ar-short.jsonl'])
        self.assertTrue(all(w['argv'][2] == '262273' for w in work[:-1]))

    def test_contaminated_control(self):
        self.plan['work'][-2]['env']['LIE_DIAG_F32_LONG_QUAD'] = '1'
        with self.assertRaises(ValueError):
            expected_work(self.plan, 'current')

    def test_read_lifetime_requires_full_census(self):
        self.assertEqual(preparation(dict(preparation=self.p)), 100)
        for field in self.p:
            with self.subTest(field=field), self.assertRaises(ValueError):
                preparation(dict(preparation={**self.p, field: int(not self.p[field])}))
