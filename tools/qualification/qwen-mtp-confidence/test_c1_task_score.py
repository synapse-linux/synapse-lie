#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
import unittest

from c1_task_score import grade


def tool(raw):
    fn = dict(name='inventory_read', arguments=raw)
    return dict(role='assistant', tool_calls=[dict(type='function', function=fn)])


class Tasks(unittest.TestCase):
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


if __name__ == '__main__':
    unittest.main()
