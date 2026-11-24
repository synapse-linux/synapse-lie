#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Independently validate bounded LIETRCE1 captures against frozen Linux formats.

This is a qualification tool, not a model or throughput benchmark. Missing,
lost, throttled, truncated or schema-mismatched records fail the whole review.
"""
import argparse
import hashlib
import io
import json
import re
import struct
from collections import Counter
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def schema(event):
    text = event["format"]
    require(hashlib.sha256(text.encode()).hexdigest() == event["format_sha256"],
            "format hash mismatch")
    ident = re.search(r"^ID: (\d+)$", text, re.M)
    name = re.search(r"^name: (\w+)$", text, re.M)
    require(ident and int(ident[1]) == event["id"], "format ID mismatch")
    require(name and name[1] == event["name"].split("/")[-1], "format name mismatch")
    fields = []
    previous_end = 0
    for line in text.splitlines():
        if "field:" not in line:
            continue
        match = re.fullmatch(r"\s*field:(.+);\s*offset:(\d+);\s*size:(\d+);\s*signed:([01]);\s*", line)
        require(match, "unparsed field")
        declaration, offset, size, signed = match.groups()
        require("__data_loc" not in declaration and "__rel_loc" not in declaration,
                "variable field requires a dedicated decoder")
        field = re.search(r"\b([A-Za-z_]\w*)(?:\[(\d+)\])?$", declaration)
        require(field, "unsupported field declaration")
        key, array = field.groups()
        offset, size, signed = int(offset), int(size), bool(int(signed))
        require(offset >= previous_end and size > 0 and offset + size <= 65536,
                "overlapping or oversized field")
        require(array is not None or size in (1, 2, 4, 8), "unsupported scalar width")
        require(not any(item[0] == key for item in fields), "duplicate field")
        fields.append((key, offset, size, signed, array is not None))
        previous_end = offset + size
    require(fields[:4] == [("common_type", 0, 2, False, False),
                           ("common_flags", 2, 1, False, False),
                           ("common_preempt_count", 3, 1, False, False),
                           ("common_pid", 4, 4, True, False)], "common fields mismatch")
    require(set(event.get("expect", {})).issubset({f[0] for f in fields}),
            "unknown expected field")
    return fields, previous_end


def decode(stream, manifest, lifecycle, emit=None):
    require(manifest["clock"] == "CLOCK_MONOTONIC", "unsupported clock")
    cpus = manifest["cpus"]
    require(cpus and len(cpus) == len(set(cpus)) and all(type(c) is int and c >= 0 for c in cpus),
            "invalid CPU list")
    events = manifest["events"]
    require(1 <= len(events) <= 8, "invalid event count")
    require(len({event["name"] for event in events}) == len(events)
            and len({event["id"] for event in events}) == len(events), "duplicate event")
    schemas = [schema(event) for event in events]
    require(len(lifecycle) == 2, "missing or duplicate lifecycle records")
    ready, final = lifecycle
    require(ready["ready"] is True and ready["clock"] == manifest["clock"]
            and ready["events"] == len(events) and ready["cpu_count"] == len(cpus)
            and ready["uid"] == manifest["uid"] and ready["gid"] == manifest["gid"],
            "readiness identity mismatch")
    require(final["exit_code"] == 0 and final["reason"] in ("duration", "requested")
            and final["lost"] == 0 and final["throttled"] == 0
            and final["malformed"] is False, "incomplete collector lifecycle")
    require(final["event_count_read"] == final["samples"]
            and final["enabled_ns_sum"] == final["running_ns_sum"] > 0,
            "counter/ring mismatch or incomplete scheduling")
    require(0 < ready["start_ns"] <= final["end_ns"], "invalid lifecycle clocks")
    require(stream.read(8) == b"LIETRCE1", "invalid magic")
    records = 0
    total_bytes = 8
    counts, per_ring_time = Counter(), {}
    first_ns, last_ns = None, None
    while prefix := stream.read(16):
        require(len(prefix) == 16, "truncated prefix")
        event_index, cpu, length, reserved = struct.unpack("<IIII", prefix)
        require(reserved == 0 and event_index < len(events) and cpu in cpus,
                "invalid prefix identity")
        require(44 <= length <= 65535, "invalid record size")
        record = stream.read(length)
        require(len(record) == length, "truncated record")
        kind, misc, size = struct.unpack_from("<IHH", record)
        require(kind == 9, "non-sample/lost/throttle record")
        require(size == length, "header size mismatch")
        pid, tid, ns, sample_cpu, cpu_reserved, raw_size = struct.unpack_from("<IIQIII", record, 8)
        require(sample_cpu == cpu and cpu_reserved == 0, "sample CPU mismatch")
        require(raw_size >= 8 and raw_size <= length - 36 and length - 36 - raw_size <= 7,
                "invalid raw size")
        require(0 < ns <= final["end_ns"], "sample outside capture clocks")
        # FDs are enabled one by one just before READY. Such pre-READY samples
        # are retained, never silently charged to the target read interval.
        ring = (event_index, cpu)
        require(ns >= per_ring_time.get(ring, 0), "per-ring clock reversal")
        per_ring_time[ring] = ns
        raw = record[36:36 + raw_size]
        fields, end = schemas[event_index]
        require(end <= len(raw) <= end + 7, "raw schema size mismatch")
        values = {}
        for key, offset, width, signed, array in fields:
            part = raw[offset:offset + width]
            values[key] = part.hex() if array else int.from_bytes(part, "little", signed=signed)
        event = events[event_index]
        require(values["common_type"] == event["id"] and values["common_pid"] == tid,
                "tracepoint ID/thread mismatch")
        require(all(values[key] == value for key, value in event.get("expect", {}).items()),
                "event escaped exact filter")
        if emit:
            emit(dict(event=event["name"], event_index=event_index, cpu=cpu,
                      pid=pid, tid=tid, time_ns=ns, misc=misc, fields=values))
        counts[event["name"]] += 1
        records += 1
        total_bytes += 16 + length
        first_ns = ns if first_ns is None else min(first_ns, ns)
        last_ns = ns if last_ns is None else max(last_ns, ns)
    require(records > 0 and records == final["samples"] == final["records"],
            "record count mismatch or empty capture")
    require(total_bytes == final["bytes"], "byte count mismatch")
    require(all(counts[event["name"]] >= event.get("minimum_samples", 0) for event in events),
            "required event missing")
    return dict(complete=True, records=records, bytes=total_bytes, events=dict(counts),
                first_ns=first_ns, last_ns=last_ns, performance_claim=False)


def self_test():
    text = "name: fixture\nID: 7\nformat:\n"
    specs = [("unsigned short common_type", 0, 2, 0),
             ("unsigned char common_flags", 2, 1, 0),
             ("unsigned char common_preempt_count", 3, 1, 0),
             ("int common_pid", 4, 4, 1), ("unsigned long i_ino", 8, 8, 0)]
    text += "".join(f"\tfield:{name};\toffset:{offset};\tsize:{size};\tsigned:{signed};\n"
                    for name, offset, size, signed in specs)
    manifest = dict(clock="CLOCK_MONOTONIC", cpus=[2], uid=1000, gid=1000,
                    events=[dict(name="fixture", id=7, format=text,
                                 format_sha256=hashlib.sha256(text.encode()).hexdigest(),
                                 expect=dict(i_ino=123), minimum_samples=1)])
    raw = struct.pack("<HBBiQ", 7, 0, 0, 43, 123)
    record = struct.pack("<IHHIIQIII", 9, 1, 56, 42, 43, 15, 2, 0, len(raw)) + raw + b"\0" * 4
    binary = b"LIETRCE1" + struct.pack("<IIII", 0, 2, len(record), 0) + record
    lifecycle = [dict(ready=True, clock="CLOCK_MONOTONIC", events=1, cpu_count=1,
                      uid=1000, gid=1000, pid=44, start_ns=10),
                 dict(exit_code=0, reason="requested", records=1, samples=1,
                      bytes=len(binary), lost=0, throttled=0, malformed=False, end_ns=20,
                      event_count_read=1, enabled_ns_sum=10, running_ns_sum=10)]
    require(decode(io.BytesIO(binary), manifest, lifecycle)["complete"], "valid fixture failed")
    def changed(offset, value, width=4):
        data = bytearray(binary)
        data[offset:offset + width] = int(value).to_bytes(width, "little")
        return bytes(data)
    bad_bytes = [binary[:7], binary[:12], binary[:-1], changed(8, 1), changed(12, 3),
                 changed(20, 1), changed(24, 2), changed(24, 5), changed(30, 48, 2),
                 changed(48, 3), changed(52, 1), changed(56, 100), changed(60, 8, 2),
                 changed(64, 44), changed(68, 456, 8), changed(40, 30, 8)]
    rejected = 0
    for data in bad_bytes:
        try:
            decode(io.BytesIO(data), manifest, lifecycle)
        except ValueError:
            rejected += 1
        else:
            raise AssertionError("malformed capture accepted")
    for key, value in [("lost", 1), ("throttled", 1), ("malformed", True),
                       ("samples", 0), ("records", 0), ("bytes", len(binary) + 1),
                       ("exit_code", 1), ("reason", "cancelled"),
                       ("event_count_read", 2), ("enabled_ns_sum", 11), ("running_ns_sum", 0)]:
        changed_life = [lifecycle[0], dict(lifecycle[1], **{key: value})]
        try:
            decode(io.BytesIO(binary), manifest, changed_life)
        except ValueError:
            rejected += 1
        else:
            raise AssertionError("incomplete lifecycle accepted")
    wrong_schema = json.loads(json.dumps(manifest))
    wrong_schema["events"][0]["format_sha256"] = "0" * 64
    try:
        decode(io.BytesIO(binary), wrong_schema, lifecycle)
    except ValueError:
        rejected += 1
    else:
        raise AssertionError("wrong schema accepted")
    print(json.dumps(dict(self_test=True, negative_checks=rejected, GPU_used=False)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--lifecycle", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.self_test:
        self_test()
        return
    require(all((args.capture, args.manifest, args.lifecycle, args.output)), "missing paths")
    manifest = json.loads(args.manifest.read_text())
    lifecycle = [json.loads(line) for line in args.lifecycle.read_text().splitlines()]
    with args.capture.open("rb") as stream, args.output.open("x") as output:
        result = decode(stream, manifest, lifecycle,
                        lambda item: output.write(json.dumps(item, sort_keys=True) + "\n"))
    print(json.dumps(result, sort_keys=True))


if __name__ == "__main__":
    main()
