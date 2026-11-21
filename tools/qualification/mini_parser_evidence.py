# SPDX-License-Identifier: MIT
"""Classify original Terminus trajectory evidence without treating prose as JSON.

With Harbor 0.20.0 raw_content=False, accepted Step.message is analysis/plan
prose. Only a rejected-response step keeps the raw LLM content. Its original
error-feedback prefix identifies that branch. Bind the original source and
parser before using this helper; never substitute a parser for the benchmark.
"""
import hashlib

ERROR_FEEDBACK = 'Previous response had parsing errors:\nERROR:'


def response_evidence(step, original_parser):
    if not isinstance(step, dict) or step.get('source') != 'agent':
        raise ValueError('Expected original agent step')
    message = step.get('message')
    reasoning = step.get('reasoning_content')
    metrics = step.get('metrics')
    if not isinstance(message, str) or reasoning is not None and not isinstance(reasoning, str):
        raise ValueError('Invalid native response text')
    if not isinstance(metrics, dict) or type(metrics.get('completion_tokens')) is not int or metrics['completion_tokens'] < 0:
        raise ValueError('Invalid native usage')
    observation = step.get('observation') or {}
    if not isinstance(observation, dict):
        raise ValueError('Invalid native observation')
    results = observation.get('results') or []
    if not isinstance(results, list) or any(not isinstance(r, dict) for r in results):
        raise ValueError('Invalid native feedback')
    rejected = any(isinstance(r.get('content'), str) and
                   r['content'].startswith(ERROR_FEEDBACK) for r in results)
    if rejected and step.get('tool_calls'):
        raise ValueError('Rejected native response cannot have executed calls')
    record = dict(content_scope='RAW_REJECTED_RESPONSE' if rejected else 'NORMALIZED_ACCEPTED_TURN',
                  message_bytes=len(message.encode()), reasoning_bytes=len((reasoning or '').encode()),
                  completion_tokens=metrics['completion_tokens'],
                  message_sha256=hashlib.sha256(message.encode()).hexdigest(),
                  native_parser_rejection_recorded=rejected,
                  original_parser_replayed=False, parser_error_category=None,
                  commands_executed_inferred=False, private_text_exported=False)
    if not rejected:
        # Successful trajectories do not preserve the complete raw JSON.
        # Re-parsing their analysis/plan text would create false failures.
        return record
    parsed = original_parser.parse_response(message)
    error = parsed.error
    if not isinstance(error, str):
        raise ValueError('Invalid original parser result')
    category = 'OTHER' if error else None
    for prefix, name in [('No valid JSON', 'NO_JSON_OBJECT'),
                         ('Invalid JSON:', 'INVALID_JSON'),
                         ('Missing required fields:', 'MISSING_FIELDS'),
                         ('Response must be a JSON object', 'NOT_OBJECT'),
                         ('Commands must be a list', 'COMMAND_SCHEMA'),
                         ("Field 'commands' must be an array", 'COMMAND_SCHEMA'),
                         ('Command ', 'COMMAND_SCHEMA')]:
        if error.startswith(prefix):
            category = name
            break
    if not message.strip():
        category = 'EMPTY_FINAL' if error else None
    record.update(original_parser_replayed=True,
                  parser_error_category=category,
                  original_parser_rejects=bool(error),
                  replay_matches_native_rejection=bool(error),
                  original_parser_warning=bool(parsed.warning),
                  parsed_commands=len(parsed.commands))
    return record
