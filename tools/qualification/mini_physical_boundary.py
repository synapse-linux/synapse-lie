# SPDX-License-Identifier: MIT
"""Compare one decoded physical reply with original Terminus native evidence.

The caller must bind the original parser/agent sources, canonical decoder and
physical/native turn join. This helper proves neither that join nor tokenization,
numerical correctness or task quality. It never executes a parsed command.
"""
import hashlib
import json
import math

from mini_parser_evidence import response_evidence


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _text(value):
    _require(type(value) is bytes, 'Physical channel must be decoded bytes')
    try:
        return value.decode('utf-8')
    except UnicodeDecodeError:
        raise ValueError('Physical channel is not canonical UTF-8') from None


def _calls(step):
    calls = step.get('tool_calls')
    if calls is None:
        calls = []
    _require(isinstance(calls, list), 'Invalid native call collection')
    observed = []
    for call in calls:
        _require(isinstance(call, dict), 'Invalid native call')
        name, args = call.get('function_name'), call.get('arguments')
        _require(isinstance(args, dict), 'Invalid native call arguments')
        if name == 'bash_command':
            _require(set(args) == {'keystrokes', 'duration'} and
                     isinstance(args['keystrokes'], str),
                     'Invalid native command arguments')
            duration = args['duration']
            _require(type(duration) in (int, float) and math.isfinite(duration),
                     'Invalid native command duration')
        else:
            _require(name == 'mark_task_complete' and not args,
                     'Unexpected native call kind')
        # Logical tool-call identifiers are deliberately neither compared nor
        # exported; function, ordered arguments and completion markers are.
        observed.append(dict(function_name=name, arguments=args))
    return observed


def physical_turn_evidence(step, answer_bytes, reasoning_bytes, original_parser):
    """Refuse a mismatch; return only counters/hashes for an exact joined turn.

    Native accepted messages are normalized analysis/plan prose. Parse only the
    physical answer and, for rejected turns, the native raw rejected response.
    Preserve the original agent's duration cap and completion-marker projection.
    """
    answer, reasoning = _text(answer_bytes), _text(reasoning_bytes)
    native = response_evidence(step, original_parser)
    _require(reasoning == (step.get('reasoning_content') or ''),
             'Physical/native reasoning mismatch')
    parsed = original_parser.parse_response(answer)
    _require(isinstance(parsed.error, str), 'Invalid original parser result')
    rejected = native['native_parser_rejection_recorded']
    _require(bool(parsed.error) == rejected, 'Physical/native parser outcome mismatch')
    observed = _calls(step)
    duration_caps = 0
    if rejected:
        _require(answer == step['message'] and not observed and
                 native['replay_matches_native_rejection'],
                 'Physical/native rejected response mismatch')
    else:
        parts = []
        if parsed.analysis:
            parts.append(f'Analysis: {parsed.analysis}')
        if parsed.plan:
            parts.append(f'Plan: {parsed.plan}')
        _require(step['message'] == '\n'.join(parts),
                 'Physical/native analysis-plan projection mismatch')
        expected = []
        for command in parsed.commands:
            _require(isinstance(command.keystrokes, str) and
                     type(command.duration) in (int, float) and
                     math.isfinite(command.duration), 'Invalid original parsed command')
            duration_caps += command.duration > 60
            expected.append(dict(function_name='bash_command', arguments=dict(
                keystrokes=command.keystrokes, duration=min(command.duration, 60))))
        if parsed.is_task_complete:
            expected.append(dict(function_name='mark_task_complete', arguments={}))
        _require(observed == expected, 'Physical/native command-completion mismatch')
    return dict(schema='lie.native-mini-physical-turn.v1', boundary_matches=True,
        native_parser_rejection=rejected,
        parser_error_category=native['parser_error_category'],
        original_parser_warning=bool(parsed.warning),
        physical_answer_sha256=hashlib.sha256(answer_bytes).hexdigest(),
        physical_reasoning_sha256=hashlib.sha256(reasoning_bytes).hexdigest(),
        native_projection_sha256=hashlib.sha256(json.dumps(observed,
            sort_keys=True).encode()).hexdigest(),
        native_commands=sum(c['function_name'] == 'bash_command' for c in observed),
        native_completion_markers=sum(c['function_name'] == 'mark_task_complete'
                                      for c in observed),
        original_duration_cap_applications=duration_caps,
        normalized_native_prose_reparsed=False,
        caller_must_verify_source_decoder_and_join=True,
        numerical_correctness_assessed=False, task_quality_assessed=False,
        commands_executed=False, exports_raw_text=False)
