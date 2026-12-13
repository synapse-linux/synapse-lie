#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Score the three retained first-chunk HTTP tasks without executing model output."""
import json


def unique_object(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError('repeated field')
        result[key] = value
    return result


def integer_field(raw, key, expected):
    if not isinstance(raw, str):
        return False
    value = json.loads(raw, object_pairs_hook=unique_object)
    return (isinstance(value, dict) and list(value) == [key] and
            type(value[key]) is int and value[key] == expected)


def grade(task, message, finish):
    if task not in ('exact_recall', 'structured_math', 'typed_tool'):
        raise ValueError('unknown task')
    if not isinstance(message, dict) or message.get('role') != 'assistant':
        return False
    text = message.get('content')
    calls = message.get('tool_calls')
    try:
        if task == 'typed_tool':
            if finish != 'tool_calls' or not isinstance(calls, list) or len(calls) != 1:
                return False
            call = calls[0]
            fn = call['function']
            return (call['type'] == 'function' and fn['name'] == 'inventory_read' and
                    integer_field(fn['arguments'], 'id', 731))
        if calls or finish != 'stop' or not isinstance(text, str):
            return False
        if task == 'exact_recall':
            return text.strip() == 'VIOLET-42'
        return integer_field(text, 'remaining', 17 * 23 - 29)
    except (ValueError, KeyError, TypeError, RecursionError):
        return False
