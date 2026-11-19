# SPDX-License-Identifier: MIT
"""Locate repeated native exchanges and account their prompt growth."""
import datetime

from mini_periodic_fingerprints import periodic_runs
from mini_trajectory_audit import fingerprint, summarize


def boundary(trajectory):
    summary = summarize(trajectory)
    agents = [step for step in trajectory['steps'] if step['source'] == 'agent']
    sequences = dict(actions=[], actions_and_feedback=[], full_roundtrip=[])
    terminal_keys, input_action_keys, poll_keys = [], [], []
    eligible = 0
    eligible_polls = 0
    input_turns = 0
    for ordinal, step in enumerate(agents):
        actions = []
        normalized = []
        has_input = False
        calls = step.get('tool_calls') or []
        only_polls = bool(calls)
        for call in calls:
            name = call.get('function_name')
            args = call['arguments']
            key = fingerprint(dict(function=name, arguments=args))
            actions.append(key)
            only_polls = only_polls and name == 'bash_command' and args.get('keystrokes') == ''
            # Even a lone newline can submit input. An empty poll only waits.
            if name == 'bash_command' and args['keystrokes'] != '':
                has_input = True
                if 'duration' in args:
                    key = fingerprint(dict(function=name,
                                           arguments={k: v for k, v in args.items() if k != 'duration'}))
            normalized.append(key)
        observation = step.get('observation')
        feedback = [row['content'] for row in observation['results']] if observation else []
        sequences['actions'].append(fingerprint(actions))
        sequences['actions_and_feedback'].append(fingerprint(dict(actions=actions, feedback=feedback)))
        sequences['full_roundtrip'].append(fingerprint(dict(message=step.get('message'),
                                                           actions=actions, feedback=feedback)))
        barrier = fingerprint(dict(ineligible_agent_index=ordinal))
        if has_input:
            input_action_keys.append(fingerprint(normalized))
            input_turns += 1
        else:
            input_action_keys.append(barrier)
        if has_input and feedback:
            terminal_keys.append(fingerprint(dict(actions=normalized, feedback=feedback)))
            eligible += 1
        else:
            # Keep this ordinal in the sequence, so a gap cannot join two cycles.
            terminal_keys.append(barrier)
        if only_polls and feedback:
            poll_keys.append(sequences['actions_and_feedback'][-1])
            eligible_polls += 1
        else:
            poll_keys.append(barrier)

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
                terminal_input_feedback_cycles=dict(eligible_turns=eligible,
                    barrier_turns=len(agents)-eligible, periods=periodic_runs(terminal_keys),
                    action_only_eligible_turns=input_turns,
                    action_only_periods=periodic_runs(input_action_keys)),
                terminal_poll_feedback_cycles=dict(eligible_turns=eligible_polls,
                    barrier_turns=len(agents)-eligible_polls, periods=periodic_runs(poll_keys)),
                prompt_usage_is_not_physical_KV_state_proof=True,
                native_span_is_not_model_or_device_timing=True,
                task_verdict_inferred=False, root_cause_isolated=False, exports_raw_text=False)


if __name__ == '__main__':
    import argparse
    import json
    from pathlib import Path

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('trajectory', type=Path)
    args = parser.parse_args()
    print(json.dumps(boundary(json.loads(args.trajectory.read_bytes())), indent=2))
