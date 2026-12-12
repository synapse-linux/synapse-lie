# SPDX-License-Identifier: MIT
"""Reconcile one native C1 prompt and its decode calls with PLE stage waits."""
import json


def require_c1(condition, message):
    if not condition:
        raise ValueError(message)


def c1_calls(lines, job):
    """Use only the scheduler clock and keep time outside a service explicit."""
    meta, = [json.loads(s.split(' ', 1)[1]) for s in lines if s.startswith('G01_INTERVALS ')]
    events = [json.loads(s.split(' ', 1)[1]) for s in lines if s.startswith('G01_EVENT ')]
    mode, count, lost, calls = meta
    require_c1(mode == 0 and not lost and count == len(events) and calls == job['decode_calls'],
               'missing trace or wrong inherited policy')
    require_c1(events and events[0][1] == 0 and events[-1][1] == 11, 'lifecycle')
    session = events[0][-1][0][0]
    active = None
    last = emitted = 0
    prefill, decode = [], []
    for i, (serial, kind, when, duration, status, rows) in enumerate(events, 1):
        require_c1(serial == i and when >= last and len(rows) == 1 and status == 0, 'event order')
        last = when
        ident, position, tokens, outcome = rows[0]
        require_c1(ident == session and outcome == 0, 'wrong session or failed operation')
        if kind in (1, 3):
            require_c1(not active and len(prefill) == int(kind == 3), 'overlap or missing prefill')
            active = (kind, when)
        elif kind in (2, 4):
            require_c1(active and active[0]+1 == kind and 0 < duration <= when-active[1],
                       'unpaired service interval')
            if kind == 2:
                require_c1(position == tokens == 2048, 'prefill frontier')
                prefill.append((active[1], when, duration))
            else:
                require_c1(tokens > 0, 'empty decode')
                emitted += tokens
                decode.append((active[1], when, duration, tokens))
            active = None
        else:
            require_c1((i == 1 and kind == 0) or (i == count and kind == 11) or kind in (5, 6),
                       'unexpected lifecycle or cache event')
    require_c1(not active and len(prefill) == 1 and len(decode) == calls and
               emitted == job['output_tokens'] == 128, 'incomplete request')
    service = sum(item[2] for item in decode)
    remainder = job['checkpoint_decode_ns'] - service
    require_c1(remainder >= 0, 'decode service exceeds timer')
    # Only complete, synchronously returned stage copies have these timestamps.
    small = []
    for line in lines:
        if not line.startswith('{"ple_dependency_probe":true,'):
            continue
        row = json.loads(line)
        if not row['event'].startswith('stage_finish_') or row['rows'] >= 512:
            continue
        require_c1(row['clock_valid'] and row['status'] == row['io_status'] == 0 and
                   0 < row['submitted_ns'] <= row['ready_ns'] <= row['end_ns'] and
                   0 < row['start_ns'] <= row['end_ns'], 'invalid small stage')
        small.append((row['start_ns'], row['end_ns'], max(0, row['ready_ns']-row['start_ns'])))
    nested = [sum(w for a, b, w in small if start <= a <= b <= end)
              for start, end, _, _ in decode]
    contained = sum(1 for a, b, _ in small if any(s <= a <= b <= e for s, e, _, _ in decode))
    return dict(prefill_service_ns=prefill[0][2], decode_service_ns=service,
                outside_decode_service_ns=remainder, decode_call_ns=[r[2] for r in decode],
                emitted=[r[3] for r in decode], small_stages=len(small),
                small_inside_decode=contained, small_wait_ns=sum(w for _, _, w in small),
                wait_by_call_ns=nested)
