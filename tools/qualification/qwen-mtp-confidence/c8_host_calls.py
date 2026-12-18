# SPDX-License-Identifier: MIT
"""Decode the bounded dictionary written by c8_launch_observer.c."""
from collections import Counter
import re


def host_calls(lines):
    shapes, calls, pending, payload = [], {}, None, None
    used = set()
    for line in lines:
        if line.startswith("G01_HTTP trace "):
            serial, kind, status, rows, *_ = map(int, line.split()[2:])
            if pending is not None:
                if kind != 4 or status or rows != 8 or not payload:
                    raise ValueError("unmatched eight-row return")
                calls[pending] = payload
                pending = payload = None
            elif kind == 3 and rows == 8:
                if status or serial in calls:
                    raise ValueError("duplicate or failed eight-row call")
                pending = serial
            continue
        if not line.startswith("HOST_"):
            continue
        if pending is None or payload is not None:
            raise ValueError("out of order host observation")
        if line.startswith("HOST_SHAPE "):
            key, offset, gx, gy, gz, bx, by, bz, shared = map(int, line.split()[1:])
            shape = (offset, gx*bx, gy*by, gz*bz, bx, by, bz, shared)
            if (min(shape[:-1]) <= 0 or shared < 0 or key != len(shapes)
                    or key >= 512 or shape in shapes):
                raise ValueError("invalid or duplicate host shape")
            shapes.append(shape)
        elif line.startswith("HOST_CALL "):
            _, serial, size, data = line.split()
            if (int(serial) != pending or not 1 <= int(size) <= 8192
                    or len(data) != 4*int(size) or not re.fullmatch("[0-9a-f]+", data)):
                raise ValueError("invalid host call framing")
            ids = [int(data[i:i+4], 16) for i in range(0, len(data), 4)]
            if max(ids) >= len(shapes):
                raise ValueError("undefined launch shape")
            used.update(ids)
            payload = [shapes[i] for i in ids]
        else:
            raise ValueError("invalid host launch")
    if pending is not None or not calls or used != set(range(len(shapes))):
        raise ValueError("incomplete host trace")
    return calls


def probe_summary(pin, row, events, lines, grants, calls):
    """Check all submitted batches in addition to the prior independent checks."""
    def require(ok, message):
        if not ok:
            raise ValueError(message)

    observed = host_calls(lines)
    require(events["gaps"] == [1]*7 and events["routes"] == [[36, 0, 46, 46]]*32,
            "changed prefill dispatch or grant")
    require(len(calls) == 99 and [c["width"] for c in calls] == events["widths"]
            and len(observed) == 77 and sum(c["target"] == 16 for c in calls) == 76,
            "missing full-width calls")
    require(row["drafts_match"] and row["exact_rows"] == 8
            and (row["accepted"], row["drafted"]) == (330, 686), "changed output")
    return dict(plan_sha256=pin, diagnostic_only=True, grants=grants, trial=row,
                frontiers=events["frontiers"], submissions=sum(map(len, observed.values())),
                lengths=dict(Counter(map(len, observed.values()))))
