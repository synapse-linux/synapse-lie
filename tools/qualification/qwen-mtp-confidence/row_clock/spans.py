# SPDX-License-Identifier: MIT
"""Disjoint reader intervals for the single-pool C1 qualification binary."""
from collections import defaultdict
import json


def require(cond, reason):
    if not cond:
        raise ValueError(reason)


def union(spans):
    end = total = 0
    for a, b in sorted(spans):
        total += max(0, b-max(a, end))
        end = max(b, end)
    return total


def clocks(lines):
    def records(key, width):
        for line in lines:
            if line.startswith(key+" "):
                values = json.loads(line[len(key)+1:])
                require(len(values) == width and all(type(n) is int and n >= 0 for n in values), key)
                yield values

    batches = defaultdict(list)
    for generation, *batch in records("G01_BATCH", 13):
        batches[generation].append(batch)
    result = []
    worker_end = {}
    for ticket in records("G01_TICKET", 10):
        gen, rows, jobs, copies, submit, finalize, begin, end, ready, collected = ticket
        require(gen == len(result)+1 and 0 < submit <= finalize <= begin <= end <= ready <= collected,
                "ticket order")
        # A small gather harvests cached rows before the worker queue.
        # The large first prompt is required to issue all 32,055 unique reads.
        require((rows == 32768 and jobs == 32055 and copies == 713) or
                (0 < rows < 1024 and copies < rows and jobs+copies <= rows), "row accounting")
        service, reads = [], []
        prior_claim = submit
        issued = calls = nbytes = sum_pread = longest = last_return = 0
        for batch in batches.pop(gen, []):
            worker, first, n, claim, start, stop, returned, count, size, elapsed, peak, offset = batch
            require(first == issued and n == min(8 if jobs >= 1024 else 1, jobs-issued) and n > 0,
                    "job order")
            require(prior_claim <= claim <= start <= stop <= returned <= finalize and
                    worker_end.get(worker, 0) <= claim, "batch order")
            prior_claim = claim
            require(count == n and size == n*320 and 0 <= peak <= elapsed <= stop-start
                    and elapsed <= count*peak, "physical reads")
            if peak:
                require(start <= offset <= offset+peak <= stop, "longest read")
                reads.append((offset, offset+peak))
            worker_end[worker] = returned
            service.append((start, stop))
            issued += n
            calls += count
            nbytes += size
            sum_pread += elapsed
            longest = max(longest, peak)
            last_return = max(last_return, returned)
        require(issued == jobs, "missing jobs")
        first_start = min((a for a, _ in service), default=submit)
        last_stop = max((b for _, b in service), default=submit)
        if not service:
            last_return = submit
        active = union(service)
        parts = dict(to_first_start=first_start-submit, worker_union=active,
                     between_workers=last_stop-first_start-active,
                     last_return=last_return-last_stop, completion=finalize-last_return,
                     copy_begin=begin-finalize, copies=end-begin, publication=ready-end)
        require(min(parts.values()) >= 0 and sum(parts.values()) == ready-submit, "ticket partition")
        result.append(dict(generation=gen, rows=rows, copies=copies, harvested=rows-copies-jobs,
                           calls=calls, bytes=nbytes,
                           submitted_ns=submit, ready_ns=ready, collected_ns=collected,
                           parts_ns=parts, largest_pread_ns=longest,
                           longest_read_union_ns=union(reads), sum_pread_ns=sum_pread))
    require(result and not batches, "missing ticket or orphan worker")
    return result
