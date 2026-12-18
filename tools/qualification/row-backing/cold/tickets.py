# SPDX-License-Identifier: MIT
"""Reduce private row receipts by prompt generation in submission order."""
import json


def verify(ok, reason):
    if not ok:
        raise ValueError(reason)


def partitions(lines, trial, storage, demand):
    def records(key):
        return [json.loads(v.split(' ', 1)[1]) for v in lines if v.startswith(key + ' ')]
    [(a, b, pages)] = records('G01_EMPTY')
    verify(all(type(n) is int and n > 0 for n in (a, b, pages))
           and a != b and pages == 25000120, 'cold views')
    parts = []
    prior = 0
    events = records('G01_COLD')
    for n, event in enumerate(events, 1):
        verify(all(type(v) is int and v >= 0 for v in event), 'counter domain')
        g, size, pp, primary, plain, calls, submit, ready, wait, collect = event
        verify(g == n and prior < submit <= ready <= collect and
               (not wait or submit <= wait <= ready), 'ticket order')
        prior = submit
        verify(primary + plain <= size and primary + plain <= calls, 'count overflow')
        if pp:
            verify(pp == 1 and size == 32768 and len(parts) < 4, 'prefill shape')
            parts.append(dict(pp=[0,0], demand=[0,0], pp_wait_ns=0, demand_wait_ns=0,
                              pp_ready_ns=0, demand_calls=0, demand_tickets=0))
            parts[-1]['pp_ready_ns'] = ready - submit
        else:
            verify(parts and 0 < size <= 48 and (trial or plain == 0), 'demand routing')
            parts[-1]['demand_calls'] += calls
            parts[-1]['demand_tickets'] += 1
        key = 'pp' if pp else 'demand'
        parts[-1][key][0] += primary
        parts[-1][key][1] += plain
        if wait:
            parts[-1][key + '_wait_ns'] += ready - wait
    verify(len(parts) == 4 and all(s['demand_tickets'] for s in parts), 'frontiers')
    verify(parts[0]['pp'][0] == 0 and parts[0]['pp'][1] > 0, 'unexpected first primary')
    for i in range(2):
        verify(sum(s['pp'][i] for s in parts) == storage[i], 'prefill counter')
        if trial:
            verify(sum(s['demand'][i] for s in parts) == demand[i], 'demand counter')
    verify(sum(s['demand_calls'] for s in parts) == storage[2], 'bypass counter')
    return parts
