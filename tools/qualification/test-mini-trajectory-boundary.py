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


if __name__ == '__main__':
    unittest.main(verbosity=2)
