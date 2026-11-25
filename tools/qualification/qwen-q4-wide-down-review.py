#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Offline review of collected qwen-mxfp4-wide-down fixture outputs."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import re
import struct


WIDTH = 2560
ROWS = 237
ELEMENTS = ROWS * WIDTH
HALF_GUARD = b"\x00\x7e" * WIDTH
FLOAT_GUARD = struct.pack("<f", -10000000.0) * WIDTH
HALF_WITNESSES = {
    "q5_1": (0xc559, 0xc5a9, 0xc59a, 0xc52e),
    "q8_0": (0xc59c, 0xc65c, 0xc683, 0xc6f0),
}
HALF_OFFSETS = (11 * WIDTH, 73 * WIDTH + 127, 140 * WIDTH + 128, 180 * WIDTH + 2559)
MX_SUBNORMAL_OFFSET = 4 * (4 * WIDTH + 791)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def phase(root, name, exit_codes=(0,)):
    status = json.loads((root / f"{name}-exit.json").read_text())
    require(status["actual_exit_code"] in exit_codes and status["error"] is None, f"{name} failed")
    return (root / f"{name}.stdout").read_text()


def output(root, filename, element_bytes, guard, report):
    data = (root / filename).read_bytes()
    require(len(data) == ELEMENTS * element_bytes, f"{filename}: incorrect output size")
    require(data.endswith(guard), f"{filename}: overwritten output guard")
    report[filename] = hashlib.sha256(data).hexdigest()
    return data


def q8_midpoints(device, reference):
    # Recompute disagreeing dots in units of 2**-12 using the fixture's
    # deterministic row mapping and exact dyadic operands.
    rows = {((slot * 67 + 11) % 236): (1 + (slot >= 171), (slot * 37 + 19) % 236)
            for slot in range(236)}
    count = 0
    for index, ((actual,), (expected,)) in enumerate(
            zip(struct.iter_unpack("<H", device), struct.iter_unpack("<H", reference))):
        if actual == expected:
            continue
        require(abs(actual - expected) == 1 and expected & 1 == 0,
                f"q8_0: non-adjacent or invalid reference at output {index}")
        dst, channel = divmod(index, WIDTH)
        expert, src = rows[dst]
        numerator = 0
        for k in range(640):
            group, col = divmod(k, 32)
            raw = (channel * 19 + expert * 41 + group * 29 + col * 53 + col // 3) & 255
            code = raw if raw < 128 else raw - 256
            activation = (0, 1, -2, 4, -8)[(src * 7 + k * 3 + k // 17) % 5]
            numerator += code * activation * (1 << (2 - (expert + channel + group) % 3))
        a, b = struct.unpack("<ee", struct.pack("<HH", actual, expected))
        require(a + b == math.ldexp(numerator, -11),
                f"q8_0: non-midpoint rounding difference at output {index}")
        count += 1
    return count


def gufo(root, report, allow_q8_midpoints=False):
    stdout = phase(root, "gufo_q5_q8", (0, 1) if allow_q8_midpoints else (0,))
    midpoint_count = 0
    for kind in ("q5_1", "q8_0"):
        base = output(root, f"{kind}-reference.f16", 2, HALF_GUARD, report)
        require(all((word & 0x7c00) != 0x7c00
                    for (word,) in struct.iter_unpack("<H", base[:-len(HALF_GUARD)])),
                f"{kind}: nonfinite CPU reference")
        witnesses = tuple(struct.unpack_from("<H", base, 2 * i)[0] for i in HALF_OFFSETS)
        require(witnesses == HALF_WITNESSES[kind], f"{kind}: incorrect reference witnesses")
        control = output(root, f"{kind}-bn64.f16", 2, HALF_GUARD, report)
        candidate = output(root, f"{kind}-bn128.f16", 2, HALF_GUARD, report)
        require(control == candidate, f"{kind}: BN64 / BN128 bit mismatch")
        if kind == "q8_0" and allow_q8_midpoints:
            midpoint_count = q8_midpoints(control, base)
        else:
            require(control == base, f"{kind}: device / CPU bit mismatch")
        for bn in (64, 128):
            differences = midpoint_count if kind == "q8_0" else 0
            require(f"{kind} bn={bn} compared={ELEMENTS} bit_errors={differences}" in stdout.splitlines(),
                    f"{kind} BN{bn}: native mismatch count disagrees with raw outputs")
    status = json.loads((root / "gufo_q5_q8-exit.json").read_text())
    require(status["actual_exit_code"] == int(midpoint_count != 0),
            "Gufo native exit disagrees with recorded mismatches")
    return midpoint_count


def mxfp4(root, report):
    stdout = phase(root, "mxfp4")
    require("negative_control=PASS" in stdout.splitlines(), "MXFP4 oracle negative control missing")
    base = output(root, "mxfp4-reference.f32", 4, FLOAT_GUARD, report)
    require(all(math.isfinite(x) for (x,) in struct.iter_unpack("<f", base)), "MXFP4 nonfinite CPU reference")
    (subnormal,) = struct.unpack_from("<f", base, MX_SUBNORMAL_OFFSET)
    require(subnormal == -math.ldexp(1.0, -127), "MXFP4 incorrect subnormal reference witness")
    observations = {}
    for bn, tiles in ((64, 5), (128, 3)):
        match = re.search(
            rf"^bn={bn} tiles={tiles} compared={ELEMENTS} errors=0 max_abs=([^\s]+)$",
            stdout, re.MULTILINE)
        require(match is not None, f"MXFP4 BN{bn}: missing successful scaled-error result")
        actual = output(root, f"mxfp4-bn{bn}.f32", 4, FLOAT_GUARD, report)
        (witness,) = struct.unpack_from("<f", actual, MX_SUBNORMAL_OFFSET)
        require(math.isfinite(witness) and witness < 0.0,
                f"MXFP4 BN{bn}: negative subnormal witness disappeared")
        maximum = 0.0
        for (value,), (expected,) in zip(struct.iter_unpack("<f", actual), struct.iter_unpack("<f", base)):
            require(math.isfinite(value), f"MXFP4 BN{bn}: nonfinite device output")
            maximum = max(maximum, abs(value - expected))
        reported = float(match[1])
        require(math.isclose(maximum, reported, rel_tol=6e-6), f"MXFP4 BN{bn}: raw max_abs disagrees with fixture")
        observations[str(bn)] = maximum
    return observations


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--mxfp4-only", action="store_true",
                       help="review only the Antirez MXFP4 fixture command and arrays")
    scope.add_argument("--allow-shared-q8-midpoints", action="store_true",
                       help="require exact device parity and verify each shared Q8 midpoint with integer dots")
    parser.add_argument("collection", type=Path)
    args = parser.parse_args()
    try:
        phase(args.collection, "preflight")
        hashes = {}
        gufo_comparison = {}
        if not args.mxfp4_only:
            midpoints = gufo(args.collection, hashes, args.allow_shared_q8_midpoints)
            gufo_comparison = {
                "gufo_bit_exact_elements_per_arm": ELEMENTS,
                "q8_shared_device_midpoints_vs_cpu": midpoints,
            }
        maximum = mxfp4(args.collection, hashes)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Qwen Q4 fixture review failed: {error}\n")
    print(json.dumps({
        "passed": True,
        **gufo_comparison,
        "mxfp4_max_absolute_error": maximum,
        "artifact_sha256": hashes,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
