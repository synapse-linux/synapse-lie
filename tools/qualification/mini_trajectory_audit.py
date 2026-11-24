# SPDX-License-Identifier: MIT
"""Counts and fingerprints from native Mini trajectories, without exporting text.

Exact repeated actions are observations, not proof of an unproductive loop.
Reported zero-usage steps are not counted as neural malformed responses.
"""
import collections
import datetime
import hashlib
import json
import re


def fingerprint(value):
    raw = json.dumps(value, sort_keys=True, separators=(',', ':'), ensure_ascii=True).encode()
    return hashlib.sha256(raw).hexdigest()


def _rejection_includes_warning(value):
    if not isinstance(value, str) or not value.startswith('Previous response had parsing errors:\nERROR: '):
        return False
    feedback, separator, _ = value.partition('\n\nPlease fix these issues and provide a proper ')
    return bool(separator and '\nWARNINGS: ' in feedback)


def summarize(trajectory):
    if not isinstance(trajectory, dict) or not isinstance(trajectory.get('steps'), list):
        raise ValueError('Native trajectory steps missing')
    if not trajectory['steps'] or len(trajectory['steps']) > 100000:
        raise ValueError('Empty or excessive native trajectory')
    agent, tools, messages, action_keys, feedback_keys, roundtrip_keys = [], [], [], [], [], []
    sources = collections.Counter()
    programs, markers = collections.Counter(), collections.Counter()
    ctrl_c_key_requests = ctrl_c_with_newline_requests = 0
    patterns = {name: re.compile(pattern, re.I) for name, pattern in {
        'assertion_marker': r'AssertionError', 'traceback_marker': r'Traceback \(most recent call last\)',
        'syntax_error_marker': r'SyntaxError', 'JSON_error_marker': r'JSONDecodeError',
        'missing_file_marker': r'FileNotFoundError|No such file or directory',
        'connection_refused_marker': r'ConnectionRefusedError|connection refused',
        'timeout_marker': r'TimeoutError|timed out',
        'tmux_absent_marker': r'no server running on /tmp/tmux'}.items()}
    observation_steps = forwarded_parser_warning_turns = 0
    rejected_turns_with_warnings = 0
    prompt_tokens = completion_tokens = zero_usage = 0
    for step in trajectory['steps']:
        if not isinstance(step, dict) or not isinstance(step.get('source'), str):
            raise ValueError('Invalid native step')
        # Unknown source labels are fingerprints, not arbitrary exported text.
        sources[step['source'] if step['source'] in ('system', 'user', 'agent')
                else 'other'] += 1
        if step['source'] != 'agent':
            continue
        metrics = step.get('metrics')
        if not isinstance(metrics, dict):
            raise ValueError('Agent step metrics missing')
        for name in ('prompt_tokens', 'completion_tokens'):
            if type(metrics.get(name)) is not int or metrics[name] < 0:
                raise ValueError('Invalid native token counter')
        prompt_tokens += metrics['prompt_tokens']
        completion_tokens += metrics['completion_tokens']
        zero_usage += metrics['prompt_tokens'] == metrics['completion_tokens'] == 0
        messages.append(fingerprint(step.get('message')))
        calls = step.get('tool_calls', [])
        if calls is None:
            calls = []
        if not isinstance(calls, list):
            raise ValueError('Invalid native tool call list')
        turn_actions = []
        for call in calls:
            if not isinstance(call, dict) or not isinstance(call.get('arguments'), dict):
                raise ValueError('Invalid native tool arguments')
            args = call['arguments']
            key = fingerprint(dict(function=call.get('function_name'), arguments=args))
            tools.append(key)
            turn_actions.append(key)
            if call.get('function_name') == 'bash_command':
                text = args.get('keystrokes')
                if not isinstance(text, str):
                    raise ValueError('Invalid native terminal keystrokes')
                # tmux recognizes the key name only when it is a whole argument.
                ctrl_c_key_requests += text == 'C-c'
                ctrl_c_with_newline_requests += text == 'C-c\n'
                # Harbor passes the original string to nonblocking send_keys.
                # A newline can submit pending input even when it is the only key.
                if text == '':
                    programs['EMPTY_WAIT'] += 1
                elif text.isspace():
                    programs['WHITESPACE_INPUT'] += 1
                else:
                    first = text.split(None, 1)[0]
                    programs[first if first in ('python', 'python3', 'node', 'cat', 'ls', 'pwd',
                        'grep', 'sed', 'curl', 'echo', 'printf', 'bash', 'sh', 'pytest', 'npm',
                        'git', 'find', 'head', 'tail', 'sleep') else 'OTHER'] += 1
        action_keys.append(fingerprint(turn_actions))
        observation = step.get('observation')
        contents = []
        if observation is not None:
            if not isinstance(observation, dict) or not isinstance(observation.get('results'), list):
                raise ValueError('Invalid native observation')
            observation_steps += 1
            for result in observation['results']:
                if not isinstance(result, dict) or 'content' not in result:
                    raise ValueError('Native observation content missing')
                contents.append(result['content'])
            # Terminus wraps a forwarded parser warning before the terminal
            # snapshot. Warnings printed by commands occur inside the snapshot.
            forwarded_parser_warning_turns += any(
                isinstance(value, str) and value.startswith('Previous response had warnings:\nWARNINGS: ')
                for value in contents)
            # On rejection Terminus sends both sections in one repair message.
            # A tool can print the same text, but rejected steps execute no calls.
            if not calls:
                rejected_turns_with_warnings += any(_rejection_includes_warning(value) for value in contents)
            text = json.dumps(contents, ensure_ascii=True)
            for name, pattern in patterns.items():
                markers[name] += len(pattern.findall(text))
        feedback_keys.append(fingerprint(contents))
        roundtrip_keys.append(fingerprint(dict(message=step.get('message'),
                                              actions=turn_actions, feedback=contents)))
        agent.append(step)
    if not agent:
        raise ValueError('No native agent steps')

    def repeated(keys):
        counts = collections.Counter(keys)
        longest = run = 0
        previous = None
        for key in keys:
            run = run + 1 if key == previous else 1
            longest = max(longest, run)
            previous = key
        return dict(total=len(keys), distinct=len(counts),
                    occurrences_beyond_first=sum(value - 1 for value in counts.values()),
                    maximum_count=max(counts.values(), default=0),
                    longest_consecutive=longest,
                    most_frequent=[dict(sha256=key, count=value)
                                   for key, value in counts.most_common(5)])

    def timestamp(step):
        value = step.get('timestamp')
        if value is None:
            return None
        if not isinstance(value, str) or len(value) > 64:
            raise ValueError('Invalid native timestamp')
        return datetime.datetime.fromisoformat(value).isoformat()

    return dict(schema='lie.native-mini-trajectory-counts.v2',
                native_steps=len(trajectory['steps']), sources=dict(sources),
                agent_steps=len(agent), prompt_tokens_accounted=prompt_tokens,
                completion_tokens_accounted=completion_tokens, zero_usage_agent_steps=zero_usage,
                terminal_empty_wait_calls=programs['EMPTY_WAIT'],
                terminal_nonempty_whitespace_calls=programs['WHITESPACE_INPUT'],
                forwarded_parser_warning_turns=forwarded_parser_warning_turns,
                rejected_turns_with_warnings=rejected_turns_with_warnings,
                terminal_ctrl_c_key_requests=ctrl_c_key_requests,
                terminal_ctrl_c_with_newline_requests=ctrl_c_with_newline_requests,
                exact_messages=repeated(messages),
                exact_tool_calls=repeated(tools), exact_turn_action_lists=repeated(action_keys),
                steps_with_observations=observation_steps,
                exact_observation_content_lists=repeated(feedback_keys),
                exact_message_action_observation_roundtrips=repeated(roundtrip_keys),
                terminal_program_categories=dict(programs), observation_text_marker_occurrences=dict(markers),
                observation_markers_are_not_distinct_exceptions=True,
                first_agent_timestamp=timestamp(agent[0]),
                last_agent_timestamp=timestamp(agent[-1]),
                exports_raw_text=False, task_verdict_inferred=False,
                unproductive_loop_proven=False, GPU_numerics_assessed=False)
