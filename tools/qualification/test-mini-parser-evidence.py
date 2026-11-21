# SPDX-License-Identifier: MIT
import copy
import json
from types import SimpleNamespace
import unittest

from mini_parser_evidence import ERROR_FEEDBACK, response_evidence


class Parser:
    def __init__(self, error):
        self.error = error
        self.calls = 0

    def parse_response(self, text):
        self.calls += 1
        return SimpleNamespace(error=self.error, warning='', commands=[])


def step(message='Analysis: private-analysis\nPlan: private-plan'):
    return dict(source='agent', message=message, reasoning_content='private-thought',
                metrics=dict(completion_tokens=12),
                observation=dict(results=[dict(content='private-output')]))


class Evidence(unittest.TestCase):
    def test_normalized_success_is_not_reparsed_as_raw_JSON(self):
        parser = Parser('No valid JSON found in response')
        record = response_evidence(step(), parser)
        self.assertEqual(parser.calls, 0)
        self.assertFalse(record['native_parser_rejection_recorded'])
        self.assertIsNone(record['parser_error_category'])

    def test_raw_rejection_replays_without_exporting_text(self):
        value = step('private-malformed-json')
        value['observation']['results'][0]['content'] = ERROR_FEEDBACK + ' private-preview'
        original = copy.deepcopy(value)
        parser = Parser('Invalid JSON: private-error-preview')
        record = response_evidence(value, parser)
        self.assertEqual(parser.calls, 1)
        self.assertTrue(record['replay_matches_native_rejection'])
        self.assertEqual(record['parser_error_category'], 'INVALID_JSON')
        self.assertEqual(value, original)
        self.assertNotIn('private-', json.dumps(record))

    def test_object_in_commands_field_is_a_command_schema_rejection(self):
        value = step('{"analysis":"","plan":"","commands":{}}')
        value['observation']['results'][0]['content'] = ERROR_FEEDBACK
        record = response_evidence(value, Parser("Field 'commands' must be an array"))
        self.assertEqual(record['parser_error_category'], 'COMMAND_SCHEMA')

    def test_empty_final_remains_distinct_from_missing_trajectory(self):
        value = step('')
        value['observation']['results'][0]['content'] = ERROR_FEEDBACK
        record = response_evidence(value, Parser('No valid JSON found in response'))
        self.assertEqual(record['parser_error_category'], 'EMPTY_FINAL')
        self.assertGreater(record['reasoning_bytes'], 0)
        self.assertFalse(record['commands_executed_inferred'])

    def test_parser_disagreement_is_visible_not_a_native_rescore(self):
        value = step('{}')
        value['observation']['results'][0]['content'] = ERROR_FEEDBACK
        record = response_evidence(value, Parser(''))
        self.assertFalse(record['replay_matches_native_rejection'])
        self.assertTrue(record['native_parser_rejection_recorded'])

    def test_invalid_shapes_and_impossible_branch_are_refused(self):
        with self.assertRaises(ValueError):
            response_evidence({}, Parser(''))
        for invalid in (-1, True, 1.5, None):
            value = step()
            value['metrics']['completion_tokens'] = invalid
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                response_evidence(value, Parser(''))
        value = step()
        value['observation'] = ['private-feedback']
        with self.assertRaises(ValueError):
            response_evidence(value, Parser(''))
        value = step()
        value['observation']['results'][0]['content'] = ERROR_FEEDBACK
        value['tool_calls'] = [dict()]
        with self.assertRaises(ValueError):
            response_evidence(value, Parser(''))


if __name__ == '__main__':
    unittest.main(verbosity=2)
