# SPDX-License-Identifier: MIT
import unittest

from c1_q4_quad_quality import agreement, tasks, verify_environment


class Quality(unittest.TestCase):
    def test_require_visible_and_count_parity_even_with_passing_grades(self):
        pair = dict(passes=[3, 3], identical_visible=tasks.TASKS, identical_counts=tasks.TASKS)
        self.assertTrue(agreement(pair))
        for name in ('identical_visible', 'identical_counts'):
            self.assertFalse(agreement({**pair, name: tasks.TASKS[:-1]}))
        self.assertFalse(agreement(dict(pair, passes=[3, 2])))

    def test_keep_only_the_attention_override(self):
        base = dict(LIE_DIAG_F32_LONG_QUAD='1')
        bench = dict(work=[dict(name='timing-q4-ar-quad-a',
                                env=dict(base, LIE_BENCH_FORCE_SNAPSHOT='1'))])
        verify_environment(dict(env=base), 'q4-ar', 'quad', bench)
        for env in ({}, dict(base, LIE_BENCH_FORCE_SNAPSHOT='1')):
            with self.assertRaises(ValueError):
                verify_environment(dict(env=env), 'q4-ar', 'quad', bench)

    def test_default_candidate_must_have_no_force_flag(self):
        baseline = dict(LIE_BENCH_FORCE_SNAPSHOT='1')
        bench = dict(work=[dict(name='timing-q4-ar-quad-a', env=baseline)])
        verify_environment(dict(env={}), 'q4-ar', 'quad', bench, automatic=True)
        baseline['LIE_DIAG_F32_LONG_QUAD'] = '1'
        with self.assertRaises(ValueError):
            verify_environment(dict(env={'LIE_DIAG_F32_LONG_QUAD': '1'}),
                               'q4-ar', 'quad', bench, automatic=True)
