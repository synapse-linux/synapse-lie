# SPDX-License-Identifier: MIT
"""Reconcile each synchronous decode read with its own clock and submission."""
import json

from row_clock.spans import clocks, require


def observations(lines):
    def records(key, width):
        rows = []
        for line in lines:
            if line.startswith(key+" "):
                values = json.loads(line[len(key)+1:])
                require(type(values) is list and len(values) == width and
                        all(type(n) is int and n >= 0 for n in values), key)
                rows.append(values)
        return rows

    tickets = clocks(lines)
    require(1 < len(tickets) <= 129 and tickets[0]["rows"] == 32768, "ticket count")
    (device, inode, origin, size), = records("G01_VIEW", 4)
    require(inode and size > 0 and size % 320 == 0, "backing geometry")
    spans = records("G01_VIEW_TIME", 3)
    require(len(spans) == len(tickets)-1, "submission count")
    rows = {}
    counts = {}
    for ticket, (gen, begin, end) in zip(tickets[1:], spans):
        require(gen == ticket["generation"] and ticket["rows"] <= 48 and
                ticket["submitted_ns"] <= begin <= end <= ticket["ready_ns"], "submission")
        rows[gen] = []
        counts[gen] = set()
    jobs = {}
    for gen, worker, idx, n, claim, start, stop, _, calls, length, elapsed, peak, first in records(
            "G01_BATCH", 13):
        if gen == 1:
            continue
        require(n == calls == 1 and length == 320 and elapsed == peak and
                spans[gen-2][2] <= claim and (gen, idx) not in jobs, "worker claim")
        jobs[gen, idx] = worker, start, first, peak, stop
    for (gen, idx, offset, queued, before, after, enter, first, elapsed, leave,
         cpu, blocks, voluntary, involuntary) in records("G01_READ", 14):
        require((gen, idx) in jobs and idx == len(rows[gen]), "unmatched read")
        worker, start, tick, duration, stop = jobs.pop((gen, idx))
        require((first, elapsed) == (tick, duration) and
                start <= enter <= first <= first+elapsed <= leave <= stop, "read bounds")
        require(origin <= offset <= origin+size-320 and (offset-origin) % 320 == 0 and
                offset not in counts[gen], "row offset")
        counts[gen].add(offset)
        full = 3 if offset % 4096 + 320 > 4096 else 1
        require(max(queued, before, after) <= full, "page mask")
        rows[gen].append(dict(worker=worker, row=(offset-origin)//320, offset=offset,
                              full=full, queued=queued, before=before, after=after,
                              start_ns=first, elapsed_ns=elapsed, cpu_ns=cpu, blocks=blocks,
                              voluntary=voluntary, involuntary=involuntary,
                              sample_ns=leave-enter-elapsed))
    require(not jobs, "missing read")
    result = []
    for ticket, (gen, begin, end) in zip(tickets[1:], spans):
        reads = rows[gen]
        require(len(reads) == ticket["calls"] and
                sum(r["elapsed_ns"] for r in reads) == ticket["sum_pread_ns"], "read costs")
        result.append(dict(generation=gen, sample_ns=end-begin, reads=reads))
    return dict(view=[device, inode, origin, size], decode=result)
