# SPDX-License-Identifier: MIT
"""Reconcile per-thread counters and the exact slot boundaries of each advice call."""
import json


def signature(rows):
    value = 14695981039346656037
    for row in rows:
        value = (value ^ row)*1099511628211 % (1 << 64)
    return value


def records(lines, label):
    return [json.loads(v.split(' ', 1)[1]) for v in lines if v.startswith(label+' ')]


def service(lines, prompt, enabled):
    def require(ok):
        if not ok:
            raise ValueError('invalid PLE worker receipt')

    charges = records(lines, 'G01_READ_SERVICE')
    batches = records(lines, 'G01_BATCH')
    out = {}
    next_row = 0
    for b, r in zip(batches, charges, strict=True):
        require(isinstance(r, list) and len(r) == 10 and all(type(v) is int and v >= 0 for v in r))
        gen, first, sig, count, errors, finish, blocks, voluntary, involuntary, cpu = r
        require((gen, first) == (b[0], b[2]) and b[5] <= finish <= b[6])
        require(b[8] == b[3] and b[9] == b[3]*320 and b[10] <= b[6]-finish and
                (b[11] == 0 or b[12] >= finish))
        require(count == (b[3]-1 if enabled and gen == 1 else 0) and errors == 0)
        if gen == 1:
            require(first == next_row and b[3] == min(8, len(prompt)-first))
            next_row += b[3]
            require(sig == signature(prompt[first:next_row]))
        cur = out.setdefault('pp' if gen == 1 else 'tg', dict(
            blocks=0, advised=0, setup_ns=0, voluntary=0, involuntary=0, cpu_us=0))
        cur['blocks'] += blocks
        cur['advised'] += count
        cur['setup_ns'] += finish-b[5]
        cur['voluntary'] += voluntary
        cur['involuntary'] += involuntary
        cur['cpu_us'] += cpu
    require(next_row == len(prompt) and set(out) == {'pp', 'tg'})
    return out
