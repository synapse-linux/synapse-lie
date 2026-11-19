# SPDX-License-Identifier: MIT
"""Asymmetric action/usage and privacy controls for native trajectory counts."""
import copy
import json
import unittest

from mini_trajectory_audit import summarize


def step(message, command, prompt=10, completion=2):
    return dict(source='agent', message=message,
                metrics=dict(prompt_tokens=prompt, completion_tokens=completion),
                tool_calls=[dict(function_name='bash_command',
                                 arguments=dict(keystrokes=command, duration=1))])


class Trajectory(unittest.TestCase):
    def test_repeated_message_and_actions_are_separate(self):
        record = summarize(dict(steps=[step('private-one', 'secret-command'),
            step('private-two', 'secret-command'), step('private-two', 'other-command')]))
        self.assertEqual(record['exact_messages']['distinct'], 2)
        self.assertEqual(record['exact_messages']['longest_consecutive'], 2)
        self.assertEqual(record['exact_tool_calls']['distinct'], 2)
        self.assertEqual(record['exact_tool_calls']['longest_consecutive'], 2)
        self.assertEqual(record['prompt_tokens_accounted'], 30)
        self.assertEqual(record['completion_tokens_accounted'], 6)
        encoded = json.dumps(record)
        for private in ('private-one', 'private-two', 'secret-command', 'other-command'):
            self.assertNotIn(private, encoded)
        self.assertFalse(record['unproductive_loop_proven'])

    def test_zero_usage_and_waiting_do_not_become_neural_parse_errors(self):
        record = summarize(dict(steps=[step('native-fallback', '', 0, 0),
                                      step('native-fallback', '', 0, 0)]))
        self.assertEqual(record['zero_usage_agent_steps'], 2)
        self.assertEqual(record['terminal_empty_wait_calls'], 2)
        self.assertEqual(record['completion_tokens_accounted'], 0)
        self.assertFalse(record['task_verdict_inferred'])

    def test_batched_action_counts_are_not_turn_counts(self):
        first = step('one', 'one')
        first['tool_calls'].append(copy.deepcopy(first['tool_calls'][0]))
        record = summarize(dict(steps=[dict(source='user', message='hidden'), first]))
        self.assertEqual(record['native_steps'], 2)
        self.assertEqual(record['agent_steps'], 1)
        self.assertEqual(record['exact_tool_calls']['total'], 2)
        self.assertEqual(record['exact_turn_action_lists']['total'], 1)

    def test_only_a_zero_length_payload_is_an_empty_wait(self):
        keys = ['', '\n', '\r\n', '\t', ' ', '  ls\n', 'Enter', 'EMPTY_WAIT']
        record = summarize(dict(steps=[step('private', key) for key in keys]))
        self.assertEqual(record['schema'], 'lie.native-mini-trajectory-counts.v2')
        self.assertEqual(record['terminal_empty_wait_calls'], 1)
        self.assertEqual(record['terminal_nonempty_whitespace_calls'], 4)
        self.assertEqual(record['terminal_program_categories'],
                         {'EMPTY_WAIT': 1, 'WHITESPACE_INPUT': 4, 'ls': 1, 'OTHER': 2})
        self.assertEqual(record['exact_tool_calls']['distinct'], len(keys))

    def test_same_actions_with_changing_feedback_are_not_the_same_roundtrip(self):
        items = [step('private-message', 'node private-script') for _ in range(3)]
        for item, text in zip(items, ('private-output-A', 'private-output-A', 'private-output-B')):
            item['observation'] = dict(results=[dict(content=text)])
        record = summarize(dict(steps=items))
        self.assertEqual(record['exact_turn_action_lists']['longest_consecutive'], 3)
        self.assertEqual(record['exact_observation_content_lists']['longest_consecutive'], 2)
        self.assertEqual(record['exact_message_action_observation_roundtrips']['longest_consecutive'], 2)
        self.assertEqual(record['steps_with_observations'], 3)
        self.assertEqual(record['terminal_program_categories'], dict(node=3))
        for private in ('private-message', 'private-script', 'private-output-A', 'private-output-B'):
            self.assertNotIn(private, json.dumps(record))

    def test_forwarded_warning_turns_exclude_echoed_warnings_and_rejections(self):
        warning = 'Previous response had warnings:\nWARNINGS: - Command 1: Invalid duration value, using default 1.0'
        observations = ([warning, warning], ['New Terminal Output:\n' + warning],
                        ['Previous response had parsing errors:\nERROR: invalid\nWARNINGS: x'],
                        ['Current Terminal Screen:\nDeprecationWarning'], [None])
        steps = [step('private', '') for _ in observations]
        for item, values in zip(steps, observations):
            item['observation'] = {'results': [{'content': value} for value in values]}
        self.assertEqual(summarize({'steps': steps})['forwarded_parser_warning_turns'], 1)

    def test_warning_in_native_repair_message(self):
        prefix = 'Previous response had parsing errors:\nERROR: missing field'
        trailer = '\n\nPlease fix these issues and provide a proper JSON response.'
        warning = prefix + '\nWARNINGS: - empty output' + trailer
        steps = []
        for contents, has_call in [
            ([warning, warning], False),
            ([prefix + trailer], False),
            (['New Terminal Output:\n' + warning], False),
            ([warning], True),
            ([prefix + trailer + '\nWARNINGS: echoed'], False),
        ]:
            item = step('private', 'private')
            if not has_call:
                item.pop('tool_calls')
            item['observation'] = {'results': [{'content': text} for text in contents]}
            steps.append(item)
        counts = summarize({'steps': steps})
        self.assertEqual(counts['rejected_turns_with_warnings'], 1)
        self.assertEqual(counts['forwarded_parser_warning_turns'], 0)

    def test_ctrl_c_counts_match_whole_keystroke_arguments(self):
        keys = ['C-c', 'C-c\n', 'C-c\n', 'echo C-c\n', 'C-c\r\n', '\x03', ' C-c']
        record = summarize({'steps': [step('private', key) for key in keys]})
        self.assertEqual(record['terminal_ctrl_c_key_requests'], 1)
        self.assertEqual(record['terminal_ctrl_c_with_newline_requests'], 2)

    def test_invalid_and_empty_data_cannot_report_zero_errors_as_success(self):
        for bad in ({}, dict(steps=[]), dict(steps=[dict(source='user')]),
                    dict(steps=[dict(source='agent')])):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                summarize(bad)
        for invalid in (True, -1, 1.5, None):
            item = step('one', 'one')
            item['metrics']['prompt_tokens'] = invalid
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                summarize(dict(steps=[item]))


if __name__ == '__main__':
    unittest.main(verbosity=2)
