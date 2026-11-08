# SPDX-License-Identifier: MIT
"""Locate repeated native exchanges and account their prompt-growth boundary."""
import datetime

from mini_trajectory_audit import fingerprint, summarize


def boundary(trajectory):
    summary = summarize(trajectory)
    agents = [step for step in trajectory['steps'] if step['source'] == 'agent']
    sequences = dict(actions=[], actions_and_feedback=[], full_roundtrip=[])
    for step in agents:
        actions = [fingerprint(dict(function=call.get('function_name'), arguments=call['arguments']))
                   for call in step.get('tool_calls') or []]
        observation = step.get('observation')
        feedback = [row['content'] for row in observation['results']] if observation else []
        sequences['actions'].append(fingerprint(actions))
        sequences['actions_and_feedback'].append(fingerprint(dict(actions=actions, feedback=feedback)))
        sequences['full_roundtrip'].append(fingerprint(dict(message=step.get('message'),
                                                           actions=actions, feedback=feedback)))

    def stamp(step):
        text = step.get('timestamp')
        if text is None:
            return None
        if not isinstance(text, str) or len(text) > 64:
            raise ValueError('Invalid native timestamp')
        return datetime.datetime.fromisoformat(text)

    def counts(values):
        return dict(first=values[0], last=values[-1], minimum=min(values), maximum=max(values),
                    distinct=len(set(values)), strictly_increasing_steps=sum(a < b for a, b in zip(values, values[1:])),
                    equal_steps=sum(a == b for a, b in zip(values, values[1:])),
                    decreasing_steps=sum(a > b for a, b in zip(values, values[1:])))

    def view(index):
        step = agents[index]
        moment = stamp(step)
        return dict(agent_index_zero_based=index,
                    timestamp=moment.isoformat() if moment else None,
                    prompt_tokens_accounted=step['metrics']['prompt_tokens'],
                    completion_tokens_accounted=step['metrics']['completion_tokens'],
                    message_sha256=fingerprint(step.get('message')),
                    action_feedback_sha256=sequences['actions_and_feedback'][index])

    runs = {}
    expected = dict(actions=summary['exact_turn_action_lists']['longest_consecutive'],
                    full_roundtrip=summary['exact_message_action_observation_roundtrips']['longest_consecutive'])
    for name, keys in sequences.items():
        start = best_start = 0
        best_count = 1
        for index in range(1, len(keys)):
            if keys[index] != keys[index - 1]:
                start = index
            length = index - start + 1
            if length > best_count:
                best_start, best_count = start, length
        if name in expected and best_count != expected[name]:
            raise ValueError('Boundary and existing repeat inventory disagree')
        last = best_start + best_count - 1
        first_time, last_time = stamp(agents[best_start]), stamp(agents[last])
        seconds = None
        if first_time and last_time:
            seconds = (last_time - first_time).total_seconds()
            if seconds < 0:
                raise ValueError('Repetition timestamps move backwards')
        selected = agents[best_start:last + 1]
        runs[name] = dict(consecutive=best_count, first=view(best_start), last=view(last),
            preceding=view(best_start - 1) if best_start else None,
            begins_at_first_agent_step=best_start == 0, reaches_snapshot_end=last == len(agents) - 1,
            native_timestamp_span_seconds=seconds,
            prompt_usage=counts([step['metrics']['prompt_tokens'] for step in selected]),
            completion_usage=counts([step['metrics']['completion_tokens'] for step in selected]))
    return dict(schema='lie.native-mini-repetition-boundary.v1', summary=summary, runs=runs,
                prompt_usage_is_not_physical_KV_state_proof=True,
                native_span_is_not_model_or_device_timing=True,
                task_verdict_inferred=False, root_cause_isolated=False, exports_raw_text=False)
