# SPDX-License-Identifier: MIT
"""Asymmetric boundary and feedback-changing controls, without a model."""
import datetime
import json
import unittest

from mini_trajectory_boundary import boundary


def step(index, command, feedback='private-feedback', message='private-message'):
    return dict(source='agent', timestamp=(datetime.datetime(2026, 1, 1, tzinfo=datetime.timezone.utc)
                    + datetime.timedelta(seconds=index)).isoformat(), message=message,
                metrics=dict(prompt_tokens=100 + index * 10, completion_tokens=4),
                tool_calls=[dict(function_name='bash_command', arguments=dict(keystrokes=command))],
                observation=dict(results=[dict(content=feedback)]))


class Boundary(unittest.TestCase):
    def test_longest_repetition_has_exact_boundary_and_growing_usage(self):
        value = boundary(dict(steps=[step(0, 'private-A'), step(1, 'private-A'),
            step(2, 'private-B'), step(3, 'private-B'), step(4, 'private-B')]))
        run = value['runs']['full_roundtrip']
        self.assertEqual(run['consecutive'], 3)
        self.assertEqual(run['first']['agent_index_zero_based'], 2)
        self.assertEqual(run['last']['agent_index_zero_based'], 4)
        self.assertEqual(run['preceding']['agent_index_zero_based'], 1)
        self.assertEqual(run['prompt_usage']['strictly_increasing_steps'], 2)
        self.assertEqual(run['prompt_usage']['first'], 120)
        self.assertEqual(run['prompt_usage']['last'], 140)
        self.assertEqual(run['native_timestamp_span_seconds'], 2)
        for private in ('private-A', 'private-B', 'private-feedback', 'private-message'):
            self.assertNotIn(private, json.dumps(value))

    def test_changing_feedback_breaks_a_roundtrip_but_not_action_repetition(self):
        value = boundary(dict(steps=[step(0, 'private-A', 'first'),
            step(1, 'private-A', 'second'), step(2, 'private-A', 'second')]))
        self.assertEqual(value['runs']['actions']['consecutive'], 3)
        self.assertEqual(value['runs']['actions_and_feedback']['consecutive'], 2)
        self.assertEqual(value['runs']['full_roundtrip']['first']['agent_index_zero_based'], 1)
        self.assertFalse(value['root_cause_isolated'])

    def test_invalid_empty_usage_and_reversed_time_cannot_be_qualified(self):
        for value in ({}, dict(steps=[])):
            with self.assertRaises(ValueError):
                boundary(value)
        first, second = step(1, 'same'), step(0, 'same')
        with self.assertRaises(ValueError):
            boundary(dict(steps=[first, second]))
        first['metrics']['prompt_tokens'] = True
        with self.assertRaises(ValueError):
            boundary(dict(steps=[first]))

    def test_periodic_terminal_input_retains_feedback_and_other_calls(self):
        rows = [step(i, ('private-cmd', '\n')[i % 2], message=str(i)) for i in range(6)]
        for i, row in enumerate(rows):
            row['tool_calls'][0]['arguments']['duration'] = i
        def cycles():
            return boundary(dict(steps=rows))['terminal_input_feedback_cycles']
        seen = cycles()
        strongest = seen['periods']['strongest_observed_period']
        self.assertEqual((strongest['period_turns'], strongest['complete_cycles']), (2, 3))
        self.assertEqual(seen['eligible_turns'], 6)
        self.assertNotIn('private', json.dumps(seen))
        rows[2]['tool_calls'].append(dict(function_name='mark_task_complete', arguments={}))
        self.assertIsNone(cycles()['periods']['strongest_observed_period'])
        rows[2]['tool_calls'].pop()
        rows[3]['observation']['results'][0]['content'] = 'changed'
        self.assertIsNone(cycles()['periods']['strongest_observed_period'])
        self.assertEqual(cycles()['action_only_periods']['strongest_observed_period']['period_turns'], 2)

    def test_polls_missing_feedback_and_rejections_interrupt_periods(self):
        rows = [step(i, 'cmd') for i in range(6)]
        rows[2]['tool_calls'][0]['arguments']['keystrokes'] = ''
        rows[3]['tool_calls'] = []
        rows[4]['observation'] = None
        seen = boundary(dict(steps=rows))['terminal_input_feedback_cycles']
        self.assertEqual((seen['eligible_turns'], seen['barrier_turns']), (3, 3))
        self.assertIsNone(seen['periods']['strongest_observed_period'])

    def test_identical_empty_polls_have_a_separate_period(self):
        rows = [step(i, '') for i in range(4)]
        for row in rows:
            row['tool_calls'][0]['arguments']['duration'] = 10
        polls = boundary(dict(steps=rows))['terminal_poll_feedback_cycles']
        self.assertEqual(polls['periods']['strongest_observed_period']['complete_cycles'], 4)
        rows[1]['tool_calls'][0]['arguments']['duration'] = 2
        self.assertIsNone(boundary(dict(steps=rows))['terminal_poll_feedback_cycles']
                          ['periods']['strongest_observed_period'])

    def test_missing_feedback_does_not_hide_submitted_inputs(self):
        rows = [step(i, 'cmd') for i in range(3)]
        for row in rows:
            row['observation'] = None
        seen = boundary(dict(steps=rows))['terminal_input_feedback_cycles']
        self.assertEqual((seen['eligible_turns'],seen['action_only_eligible_turns']), (0, 3))
        self.assertIsNone(seen['periods']['strongest_observed_period'])
        self.assertEqual(seen['action_only_periods']['strongest_observed_period']['complete_cycles'], 3)


if __name__ == '__main__':
    unittest.main(verbosity=2)
