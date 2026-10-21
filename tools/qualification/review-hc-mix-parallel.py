# SPDX-License-Identifier: MIT
"""Independent saved-array HC publication review; no model throughput claim."""
from array import array
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics
import struct
import sys

G = 16
H = 2560
K = 320


def exact_pair(a, b):
    if len(a) != len(b) or a != b:
        raise ValueError("Full arrays differ")


def f32(x):
    return struct.unpack("<f", struct.pack("<f", x))[0]


def numerical(actual, low, up, norm, mode):
    values = []
    for stream in range(4):
        gate = math.fsum(x * y for x, y in zip(low, up[stream]))
        r, scale, gamma = norm[stream]
        x = f32(r * f32(scale * gamma)) if mode else r
        values.append(x / (1.0 + math.exp(-gate)))
    expected = math.fsum(values) * 0.25
    error = abs(actual - expected)
    if not math.isfinite(actual) or error > 3e-5 * max(1.0, abs(expected)):
        raise ValueError(f"FP64 witness differs: {actual} versus {expected}")
    return error


def read_exact(stream, count):
    data = stream.read(count)
    if len(data) != count:
        raise ValueError("Truncated full-array archive")
    return data


def checked_array(stream, count, width, kind, active, unused=False):
    a = read_exact(stream, count * width)
    b = read_exact(stream, count * width)
    exact_pair(a, b)
    guard = b"\xa5" * (G * width)
    if a[:G * width] != guard or a[-G * width:] != guard:
        raise ValueError("Array guard changed")
    if unused and a != b"\xa5" * len(a):
        raise ValueError("Unused Q8 publication changed")
    if kind == "f32":
        values = array("f")
        values.frombytes(a)
        if not all(math.isfinite(v) for v in values[G:G + active]):
            raise ValueError("Nonfinite F32 array")
    elif kind == "f16":
        values = array("H")
        values.frombytes(a)
        if any(v & 0x7c00 == 0x7c00 for v in values[G:G + active]):
            raise ValueError("Nonfinite F16 array")
    else:
        values = None
    # Exercise this same checker with an actual one-bit output corruption.
    bad = bytearray(b)
    bad[(G + active // 2) * width] ^= 1
    try:
        exact_pair(a, bad)
    except ValueError:
        pass
    else:
        raise ValueError("Corrupt-array negative control was accepted")
    return values


def check(root, expected_plan_sha=None, timing_calls=12):
    root = Path(root)
    if sys.byteorder != "little":
        raise ValueError("Array reader requires explicit little-endian host")
    rows = [16, 17, 95, 96, 127, 128, 2047, 2048, 2049] + [96] * 6 + [2048] * 3
    patterns = [0] * 9 + [1, 2, 3] + [0] * 6
    largest_error = 0.0
    with gzip.open(root / "arrays.bin.gz", "rb") as stream:
        if read_exact(stream, 8) != b"LIEHMP01":
            raise ValueError("Wrong HC array schema")
        for case in range(36):
            serial, n, mode, pattern, nf, nh, nq, witnesses = struct.unpack(
                "<8Q", read_exact(stream, 64))
            if (serial, n, mode, pattern, nf, nh, nq, witnesses) != (
                    case, rows[case % 18], case // 18, patterns[case % 18],
                    rows[case % 18] * H + 2 * G, rows[case % 18] * H + 2 * G,
                    ((rows[case % 18] + 15) // 16) * 80 * 576 + 2 * G, 16):
                raise ValueError("Missing, reordered or malformed numerical case")
            values = checked_array(stream, nf, 4, "f32", n * H)
            checked_array(stream, nh, 2, "f16", n * H)
            checked_array(stream, nq, 1, "q8", nq - 2 * G, unused=bool(mode))
            for witness in range(16):
                index, = struct.unpack("<Q", read_exact(stream, 8))
                if index != (witness * 104729 + case * 193) % (n * H):
                    raise ValueError("Wrong witness/output address")
                low = struct.unpack("<320e", read_exact(stream, K * 2))
                up = [struct.unpack("<320e", read_exact(stream, K * 2)) for _ in range(4)]
                norm = [struct.unpack("<3f", read_exact(stream, 12)) for _ in range(4)]
                actual = values[G + index]
                largest_error = max(largest_error, numerical(actual, low, up, norm, mode))
                try:
                    numerical(actual + .125, low, up, norm, mode)
                except ValueError:
                    pass
                else:
                    raise ValueError("Wrong equal-output numerical control accepted")
        if stream.read(1):
            raise ValueError("Trailing or duplicate array records")
    logs = [json.loads(line) for line in (root / "fixture.jsonl").read_text().splitlines()]
    cases = [x for x in logs if "case" in x]
    if [x["case"] for x in cases] != list(range(36)) or any(
            not x["exact_bits"] or x["full_arrays"] != 3 for x in cases):
        raise ValueError("Numerical transcript does not match archive")
    final = logs[-1]
    if final != {"complete": True, "cases": 36, "graph_replays": 6, "graph_kernel_bindings": 16,
                 "timed_complete_arrays": 96, "refusals": 4, "retired": True,
                 "archive_closed": True, "model_inference": False}:
        raise ValueError("Incomplete fixture or retirement")
    timing = [x for x in logs if "timing_round" in x]
    if [(x["mode"], x["timing_round"]) for x in timing] != [
            (mode, r) for mode in range(2) for r in range(8)]:
        raise ValueError("Missing timing rounds")
    for x in timing:
        if (x["first"] != x["timing_round"] % 2 or x["warmup"] != (x["timing_round"] < 2)
                or x["calls"] != timing_calls or x["complete_arrays_equal"] is not True
                or any(not math.isfinite(x[k]) or x[k] <= 0 for k in ("parent_ms", "candidate_ms"))):
            raise ValueError("Unmatched or invalid timing")
    stats = {}
    for mode in range(2):
        used = [x for x in timing if x["mode"] == mode and not x["warmup"]]
        parent = statistics.mean(x["parent_ms"] / x["calls"] for x in used)
        candidate = statistics.mean(x["candidate_ms"] / x["calls"] for x in used)
        stats[str(mode)] = {"native_ms_per_operator": parent,
                            "candidate_ms_per_operator": candidate,
                            "latency_delta_percent": (candidate / parent - 1) * 100,
                            "favorable_pairs": sum(x["candidate_ms"] < x["parent_ms"] for x in used),
                            "measured_pairs": len(used), "all_samples": [x for x in timing if x["mode"] == mode]}
    archive_sha = hashlib.file_digest((root / "arrays.bin.gz").open("rb"), "sha256").hexdigest()
    return {"passed": True, "plan_sha256": expected_plan_sha,
            "full_array_pairs": 108, "FP64_witnesses": 576,
            "corrupt_array_controls": 108, "corrupt_numerical_controls": 576,
            "FP64_max_absolute_error": largest_error, "graph_replays": 6, "graph_kernel_bindings": 16,
            "timed_complete_arrays": 96, "performance": stats,
            "full_array_archive_sha256": archive_sha, "model_inference": False,
            "model_performance_claim": False, "quality_assessed": False}
