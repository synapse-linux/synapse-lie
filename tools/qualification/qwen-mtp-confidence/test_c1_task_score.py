#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
import unittest

from c1_task_score import grade
from c1_task_replay import TASKS, check_prefill, compare, normalized, preparation
from c1_bitmap_quality import verify_environment


def tool(raw):
    fn = dict(name='inventory_read', arguments=raw)
    return dict(role='assistant', tool_calls=[dict(type='function', function=fn)])


class Tasks(unittest.TestCase):
    def test_sparse_frontiers_require_four_full_chunks_and_a_tail(self):
        counts = dict(prompt_tokens=8811)
        clock = dict(prefill_tokens=8811, prefill_calls=5, cached_tokens=0, ssd_cached_tokens=0)
        check_prefill(counts, clock, 8811, 4)
        for field in clock:
            with self.subTest(field=field), self.assertRaisesRegex(ValueError, 'unqualified prefill'):
                check_prefill(counts, dict(clock, **{field: clock[field]+1}), 8811, 4)
        for length in (3051, 8192, 10240):
            with self.subTest(length=length), self.assertRaisesRegex(ValueError, 'unqualified prefill'):
                check_prefill(dict(prompt_tokens=length), dict(clock, prefill_tokens=length),
                              length, 4)
        with self.assertRaisesRegex(ValueError, 'unqualified prefill'):
            check_prefill(counts, clock, 8811, 1)

    def test_http_bitmap_controls_reject_the_wrong_override(self):
        bench = dict(work=[dict(name='timing-q2-ar-current-a', env={'LIE_BENCH_FORCE_SNAPSHOT': '1'})])
        disabled = dict(env={'LIE_DIAG_F32_BITMAP_DPP': '0'})
        automatic = dict(env={})
        verify_environment(bench, disabled, 'ar', 'control')
        verify_environment(bench, automatic, 'ar', 'auto')
        for arm, step in [('auto', disabled), ('control', automatic),
                          ('auto', dict(env={'LIE_DIAG_F32_BITMAP_DPP': '1'}))]:
            with self.subTest(arm=arm), self.assertRaisesRegex(ValueError, 'server override'):
                verify_environment(bench, step, 'ar', arm)

    def test_exact_recall(self):
        message = dict(role='assistant', content=' VIOLET-42\n')
        self.assertTrue(grade('exact_recall', message, 'stop'))
        self.assertFalse(grade('exact_recall', message, 'length'))
        self.assertFalse(grade('exact_recall', dict(message, content='VIOLET-42.'), 'stop'))

    def test_math(self):
        for raw in ('{"remaining":362,"remaining":362}', '{"remaining":362.0}', '362', 'null',
                    '{"remaining":"362"}', '{"remaining":362,"detail":"yes"}'):
            with self.subTest(raw=raw):
                self.assertFalse(grade('structured_math', dict(role='assistant', content=raw), 'stop'))
        self.assertTrue(grade('structured_math', dict(role='assistant', content='{"remaining":362}'), 'stop'))

    def test_tool(self):
        message = tool('{"id":731}')
        self.assertTrue(grade('typed_tool', message, 'tool_calls'))
        self.assertFalse(grade('typed_tool', tool('{"id":731.0}'), 'tool_calls'))
        self.assertFalse(grade('typed_tool', message, 'stop'))
        self.assertFalse(grade('typed_tool', tool('{"id":0,"id":731}'), 'tool_calls'))
        self.assertFalse(grade('typed_tool', tool('{"id":732}'), 'tool_calls'))
        message['tool_calls'] *= 2
        self.assertFalse(grade('typed_tool', message, 'tool_calls'))

    def test_harness_typo(self):
        with self.assertRaisesRegex(ValueError, 'unknown task'):
            grade('tool', {}, 'stop')

    def test_only_ephemeral_ids_are_ignored(self):
        message = tool('{"id":731}')
        choice = dict(message=message, finish_reason='tool_calls')
        before = normalized(choice)
        call = message['tool_calls'][0]
        call['id'] = 'another-id'
        self.assertEqual(normalized(choice), before)
        call['function'] = dict(call['function'], arguments='{"id":732}')
        self.assertNotEqual(normalized(choice), before)

    def test_error_and_changed_counts_are_retained(self):
        a = {name: dict(status=200, ok=True, answer='same', completion=3, drafted=1,
                        accepted=1, calls=2) for name in TASKS}
        b = a.copy()
        b['typed_tool'] = dict(status=429, ok=False)
        b['exact_recall'] = dict(a['exact_recall'], calls=3)
        result = compare(a, b)
        self.assertEqual(result['regressions'], ['typed_tool'])
        self.assertEqual(result['passes'], [3,2])
        self.assertEqual(result['identical_counts'], ['structured_math'])
        self.assertEqual(result['identical_visible'], ['exact_recall', 'structured_math'])

    def test_absence_is_distinct_from_zero_and_duplicate_is_rejected(self):
        lines = [k+' {"state":"native"}' for k in
                 ('LIE_HC_UP_PANEL_MODEL', 'LIE_HC_DOWN_TILE12', 'LIE_HC_UP_TILE12')]
        self.assertIsNone(preparation(lines)['greedy_bytes_reported'])
        self.assertEqual(preparation(lines+['LIE_Q8_SESSION_GREEDY pack_bytes=0'])
                         ['greedy_bytes_reported'], 0)
        with self.assertRaisesRegex(ValueError, 'ambiguous preparation'):
            preparation(lines+lines[:1])


if __name__ == '__main__':
    unittest.main()
