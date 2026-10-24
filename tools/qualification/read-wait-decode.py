# SPDX-License-Identifier: MIT
"""Validate owned read/scheduler records; never infer I/O from elapsed time alone."""
import argparse
import bisect
import collections
import json
import struct
from pathlib import Path

WIRE = struct.Struct("<4I8QqiI")
FIELDS = ("version", "size", "kind", "tid", "cookie", "read_start_ns", "start_ns", "end_ns",
          "offset", "bytes", "value0", "value1", "result", "stack_id", "tgid")
ERRORS = ("lost", "map_errors", "read_errors", "clock_errors", "nested_errors", "switch_errors", "stack_errors")


def union_ns(intervals):
    total = 0
    end = 0
    for a, b in sorted(intervals):
        total += max(0, b - max(a, end))
        end = max(end, b)
    return total


def symbols(text):
    """Resolve only against a separately retained same-boot symbol table."""
    result = []
    for line in text.splitlines():
        fields = line.split()
        if len(fields) >= 3:
            address = int(fields[0], 16)
            if address:
                result.append((address, fields[2]))
    result.sort()
    if not result:
        raise ValueError("missing readable kernel symbols")
    return result


def decode(data, config, lifecycle, symbol_table=None, keep_records=False):
    if not data.startswith(b"LIERDW01") or (len(data) - 8) % WIRE.size:
        raise ValueError("bad header or partial event")
    if not lifecycle or not lifecycle[0].get("ready"):
        raise ValueError("missing collector readiness")
    ready, final = lifecycle[0], lifecycle[-1]
    if (ready.get("attach_mode") != "LINK" or not ready.get("uid") or not ready.get("gid") or
            final.get("exit_code") != 0 or final.get("links_closed") is not True or
            final.get("frames_drained") is not True or final.get("reason") not in ("requested", "duration")):
        raise ValueError("incomplete capture or privilege drop")
    if any(final.get(k) != 0 for k in ERRORS):
        raise ValueError("observer integrity error")
    if not config.get("tgid") or config["begin"] >= config["end"]:
        raise ValueError("invalid target")
    stacks = {}
    for line in lifecycle[1:-1]:
        if "stack_id" in line:
            key, addresses = line["stack_id"], line["addresses"]
            if key in stacks or not 0 <= key < 4096 or not 1 <= len(addresses) <= 64 or any(
                    not isinstance(v, int) or not 0 < v < 2**64 for v in addresses):
                raise ValueError("invalid or duplicate stack")
            stacks[key] = addresses
    reads = {}
    waits = collections.defaultdict(list)
    for at in range(8, len(data), WIRE.size):
        e = dict(zip(FIELDS, WIRE.unpack_from(data, at)))
        if (e["version"] != 1 or e["size"] != WIRE.size or e["kind"] not in (1, 2) or
                not e["tid"] or e["tgid"] != config["tgid"] or e["cookie"] != config["cookie"] or
                not e["read_start_ns"] or e["start_ns"] < e["read_start_ns"] or
                e["end_ns"] < e["start_ns"] or e["start_ns"] < ready["start_ns"] or
                e["end_ns"] > final["end_ns"] or not e["bytes"] or
                e["offset"] < config["begin"] or e["offset"] + e["bytes"] > config["end"]):
            raise ValueError("invalid event identity, span or clock")
        key = e["tgid"], e["tid"], e["read_start_ns"]
        if e["kind"] == 1:
            if (key in reads or e["stack_id"] != -1 or e["start_ns"] != e["read_start_ns"] or
                    e["value0"] + e["value1"] != e["end_ns"] - e["start_ns"] or e["result"] > e["bytes"]):
                raise ValueError("invalid read accounting")
            reads[key] = e
        else:
            if (e["stack_id"] not in stacks or e["result"] or (e["value0"] and
                    not e["start_ns"] <= e["value0"] <= e["end_ns"])):
                raise ValueError("invalid wait stack or wakeup")
            waits[key].append(e)
    nw = sum(map(len, waits.values()))
    if (not reads or final.get("samples") != len(reads) + nw or final.get("bytes") != len(data) or
            any(final.get(k) != len(reads) for k in ("selected", "completed", "read_events")) or
            any(final.get(k) != nw for k in ("off_cpu_events", "wait_events"))):
        raise ValueError("incomplete records or inconsistent counters")
    if set(waits) - set(reads):
        raise ValueError("wait without parent read")
    by_tid = collections.defaultdict(list)
    by_stack = {}
    off_intervals = []
    for key, read in reads.items():
        by_tid[key[:2]].append((read["start_ns"], read["end_ns"]))
        own = sorted(waits.get(key, []), key=lambda w: w["start_ns"])
        last_end = read["start_ns"]
        off_ns = 0
        for wait in own:
            a, b, wake = wait["start_ns"], wait["end_ns"], wait["value0"]
            if (a < last_end or b > read["end_ns"] or wait["offset"] != read["offset"] or
                    wait["bytes"] != read["bytes"]):
                raise ValueError("wait overlaps or escapes its read")
            last_end = b
            off_ns += b - a
            off_intervals.append((a, b))
            stack = by_stack.setdefault(wait["stack_id"], dict(intervals=0, off_cpu_ns=0,
                before_observed_wakeup_ns=0, after_observed_wakeup_ns=0,
                unknown_wakeup_ns=0, raw_states={}))
            stack["intervals"] += 1
            stack["off_cpu_ns"] += b - a
            state = str(wait["value1"])
            stack["raw_states"][state] = stack["raw_states"].get(state, 0) + b - a
            if wake:
                stack["before_observed_wakeup_ns"] += wake - a
                stack["after_observed_wakeup_ns"] += b - wake
            else:
                stack["unknown_wakeup_ns"] += b - a
        if off_ns != read["value1"]:
            raise ValueError("missing off-CPU interval")
    for intervals in by_tid.values():
        intervals.sort()
        if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
            raise ValueError("overlapping reads on one thread")
    resolved = []
    addresses = [v[0] for v in symbol_table] if symbol_table else []
    for key, values in sorted(by_stack.items(), key=lambda kv: -kv[1]["off_cpu_ns"]):
        frames = []
        for pc in stacks[key]:
            index = bisect.bisect_right(addresses, pc) - 1
            frames.append(dict(address=pc, symbol=symbol_table[index][1] if index >= 0 else None,
                               offset=pc - addresses[index] if index >= 0 else None))
        resolved.append(dict(stack_id=key, frames=frames, **values))
    result = dict(schema="synapse-lie.read-wait-qualification.v1", valid=True,
        reads=len(reads), wait_events=nw, thread_count=len(by_tid),
        read_wall_sum_ns=sum(e["end_ns"]-e["start_ns"] for e in reads.values()),
        read_cpu_sum_ns=sum(e["value0"] for e in reads.values()),
        off_cpu_sum_ns=sum(e["value1"] for e in reads.values()),
        read_interval_union_ns=union_ns((e["start_ns"],e["end_ns"]) for e in reads.values()),
        off_cpu_interval_union_ns=union_ns(off_intervals),
        logical_requested_bytes=sum(e["bytes"] for e in reads.values()),
        failed_or_short_reads=sum(e["result"] != e["bytes"] for e in reads.values()),
        stacks=resolved, physical_IO_bytes_measured=False, model_performance_assessed=False,
        note="Concurrent sums overlap. A stack records where a reader stopped; it does not identify every upstream completion dependency.")
    if keep_records:
        result["read_records"] = list(reads.values())
        result["wait_records"] = [e for group in waits.values() for e in group]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("capture", "config", "lifecycle"):
        parser.add_argument("--"+name, type=Path, required=True)
    parser.add_argument("--symbols", type=Path)
    parser.add_argument("--records", action="store_true")
    args = parser.parse_args()
    lifecycle = [json.loads(line) for line in args.lifecycle.read_text().splitlines() if line.startswith("{")]
    print(json.dumps(decode(args.capture.read_bytes(), json.loads(args.config.read_text()), lifecycle,
        symbols(args.symbols.read_text()) if args.symbols else None, args.records), indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
