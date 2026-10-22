# SPDX-License-Identifier: MIT
"""Independent decoder for private decompression observation, not performance."""
import argparse
import json
import struct
from pathlib import Path

WIRE = struct.Struct("<II7QIIIiIIQ")
FIELDS = ("version", "size", "start_ns", "end_ns", "cpu_ns", "offset", "bytes",
          "inode", "cookie", "device", "tid", "tgid", "result", "compression", "reserved", "root_id")


def decode(data, config, lifecycle):
    if not data.startswith(b"LIEZSTD2") or (len(data) - 8) % WIRE.size:
        raise ValueError("bad header or partial event")
    if not lifecycle or not lifecycle[0].get("ready"):
        raise ValueError("missing readiness")
    ready, final = lifecycle[0], lifecycle[-1]
    if (ready.get("attach_mode") != "LINK" or ready.get("clock") != "CLOCK_MONOTONIC" or ready.get("uid", 0) == 0 or
            ready.get("gid", 0) == 0 or final.get("exit_code") != 0 or
            final.get("links_closed") is not True or
            final.get("frames_drained") is not True or
            final.get("reason") not in ("duration", "requested")):
        raise ValueError("incomplete or privileged capture")
    for field in ("lost", "map_errors", "read_errors", "clock_errors",
                  "nested_errors", "switch_errors"):
        if final.get(field) != 0:
            raise ValueError("capture counter: " + field)
    if config["begin"] >= config["end"]:
        raise ValueError("empty target span")
    records = []
    by_tid = {}
    for at in range(8, len(data), WIRE.size):
        e = dict(zip(FIELDS, WIRE.unpack_from(data, at)))
        if (e["version"] != 2 or e["size"] != WIRE.size or e["reserved"] or
                e["compression"] != 3 or not e["tid"] or not e["start_ns"] or
                e["end_ns"] < e["start_ns"] or
                e["cpu_ns"] > e["end_ns"] - e["start_ns"] or not e["bytes"] or
                e["offset"] + e["bytes"] > 2**64 - 1 or
                e["offset"] >= config["end"] or e["offset"] + e["bytes"] <= config["begin"]):
            raise ValueError("invalid event interval or ABI")
        if any(e[field] != config[field] for field in ("inode", "device", "cookie", "root_id")):
            raise ValueError("foreign identity")
        if e["end_ns"] > final["end_ns"]:
            raise ValueError("event outside capture")
        by_tid.setdefault(e["tid"], []).append((e["start_ns"], e["end_ns"]))
        e["wall_ns"] = e["end_ns"] - e["start_ns"]
        e["off_cpu_ns"] = e["wall_ns"] - e["cpu_ns"]
        records.append(e)
    if not records or any(final.get(field) != len(records) for field in
                          ("samples", "selected", "completed")) or final.get("bytes") != len(data):
        raise ValueError("empty capture or unmatched event counts")
    for intervals in by_tid.values():
        intervals.sort()
        if any(a[1] > b[0] for a, b in zip(intervals, intervals[1:])):
            raise ValueError("overlapping callback intervals for one thread")
    return dict(schema="lie-decompression-qualification-v2", events=records,
                callback_wall_sum_ns=sum(e["wall_ns"] for e in records),
                callback_cpu_sum_ns=sum(e["cpu_ns"] for e in records),
                callback_off_cpu_sum_ns=sum(e["off_cpu_ns"] for e in records),
                logical_request_bytes_sum=sum(e["bytes"] for e in records),
                # Sums may overlap across workers; none is wall critical-path time.
                physical_storage_bytes_measured=False, GPU_used=False,
                model_performance_measured=False)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--capture", type=Path, required=True)
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--lifecycle", type=Path, required=True)
    args = p.parse_args()
    result = decode(args.capture.read_bytes(), json.loads(args.config.read_text()),
                    [json.loads(line) for line in args.lifecycle.read_text().splitlines()])
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
