# SPDX-License-Identifier: MIT
"""Mutation-sensitive controls for the diagnostic physical/native boundary."""
import copy
import json
from types import SimpleNamespace
import unittest

from mini_parser_evidence import ERROR_FEEDBACK
from mini_physical_boundary import physical_turn_evidence


class Parser:
    def __init__(self, error='', commands=(), complete=False):
        self.error, self.commands, self.complete = error, commands, complete
        self.inputs = []

    def parse_response(self, text):
        self.inputs.append(text)
        return SimpleNamespace(error=self.error, warning='', commands=self.commands,
            analysis='private-analysis', plan='private-plan', is_task_complete=self.complete)


def step(commands=(), complete=False):
    calls = [dict(function_name='bash_command', arguments=dict(
        keystrokes=c.keystrokes, duration=min(c.duration, 60))) for c in commands]
    if complete:
        calls.append(dict(function_name='mark_task_complete', arguments={}))
    return dict(source='agent', message='Analysis: private-analysis\nPlan: private-plan',
        reasoning_content='private-reasoning', metrics=dict(completion_tokens=5),
        tool_calls=calls, observation=dict(results=[dict(content='private-feedback')]))


class PhysicalBoundary(unittest.TestCase):
    def test_accepted_commands_completion_and_original_duration_cap(self):
        commands = [SimpleNamespace(keystrokes='private-first\n', duration=1.),
                    SimpleNamespace(keystrokes='private-second\n', duration=120.)]
        value = step(commands, True)
        original = copy.deepcopy(value)
        parser = Parser(commands=commands, complete=True)
        record = physical_turn_evidence(value, b'private-raw-json', b'private-reasoning', parser)
        self.assertEqual(parser.inputs, ['private-raw-json'])
        self.assertEqual(record['native_commands'], 2)
        self.assertEqual(record['native_completion_markers'], 1)
        self.assertEqual(record['original_duration_cap_applications'], 1)
        self.assertFalse(record['normalized_native_prose_reparsed'])
        self.assertFalse(record['task_quality_assessed'])
        self.assertEqual(value, original)
        self.assertNotIn('private-', json.dumps(record))

    def test_completion_only_and_no_command_turns(self):
        for complete in (False, True):
            result = physical_turn_evidence(step(complete=complete), b'private-raw',
                b'private-reasoning', Parser(complete=complete))
            self.assertEqual(result['native_commands'], 0)
            self.assertEqual(result['native_completion_markers'], int(complete))

    def test_rejection_and_empty_final_preserve_raw_native_content(self):
        for text in ('private-malformed', ''):
            value = step()
            value['message'] = text
            value['observation']['results'][0]['content'] = ERROR_FEEDBACK + ' private-error'
            parser = Parser(error='No valid JSON found in response')
            result = physical_turn_evidence(value, text.encode(), b'private-reasoning', parser)
            self.assertTrue(result['native_parser_rejection'])
            self.assertEqual(parser.inputs, [text, text])
            self.assertNotIn('private-', json.dumps(result))

    def test_command_duration_completion_order_and_text_mutations_are_refused(self):
        commands = [SimpleNamespace(keystrokes='private-one\n', duration=1.),
                    SimpleNamespace(keystrokes='private-two\n', duration=2.)]
        base = step(commands, True)
        variants = []
        for key, value in [('keystrokes', 'private-corrupted'), ('duration', 3.),
                           ('duration', True), ('duration', float('nan'))]:
            changed = copy.deepcopy(base)
            changed['tool_calls'][0]['arguments'][key] = value
            variants.append(changed)
        changed = copy.deepcopy(base)
        changed['tool_calls'].reverse()
        variants.append(changed)
        changed = copy.deepcopy(base)
        changed['tool_calls'].pop()
        variants.append(changed)
        for key in ('message', 'reasoning_content'):
            changed = copy.deepcopy(base)
            changed[key] = 'private-corrupted'
            variants.append(changed)
        for index, value in enumerate(variants):
            with self.subTest(value_index=index), self.assertRaises(ValueError) as error:
                physical_turn_evidence(value, b'private-json', b'private-reasoning',
                    Parser(commands=commands, complete=True))
            self.assertNotIn('private-', str(error.exception))

    def test_rejection_disagreement_unknown_calls_and_bad_channels_are_refused(self):
        commands = [SimpleNamespace(keystrokes='private-command', duration=1.)]
        changed = step(commands)
        changed['tool_calls'][0]['function_name'] = 'private-unknown'
        for answer, reasoning, value, parser in [
                (b'private-json', b'private-reasoning', step(), Parser(error='Invalid JSON: private-error')),
                (b'private-json', b'private-reasoning', changed, Parser(commands=commands)),
                ('private-json', b'private-reasoning', step(), Parser()),
                (b'\xff', b'private-reasoning', step(), Parser())]:
            with self.assertRaises(ValueError) as error:
                physical_turn_evidence(value, answer, reasoning, parser)
            self.assertNotIn('private-', str(error.exception))


if __name__ == '__main__':
    unittest.main(verbosity=2)
