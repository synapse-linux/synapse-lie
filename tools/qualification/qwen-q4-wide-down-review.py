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


def phase(root, name):
    status = json.loads((root / f"{name}-exit.json").read_text())
    require(status["actual_exit_code"] == 0 and status["error"] is None, f"{name} failed")
    return (root / f"{name}.stdout").read_text()


def output(root, filename, element_bytes, guard, report):
    data = (root / filename).read_bytes()
    require(len(data) == ELEMENTS * element_bytes, f"{filename}: incorrect output size")
    require(data.endswith(guard), f"{filename}: overwritten output guard")
    report[filename] = hashlib.sha256(data).hexdigest()
    return data


def gufo(root, report):
    phase(root, "gufo_q5_q8")
    for kind in ("q5_1", "q8_0"):
        base = output(root, f"{kind}-reference.f16", 2, HALF_GUARD, report)
        require(all((word & 0x7c00) != 0x7c00
                    for (word,) in struct.iter_unpack("<H", base[:-len(HALF_GUARD)])),
                f"{kind}: nonfinite CPU reference")
        witnesses = tuple(struct.unpack_from("<H", base, 2 * i)[0] for i in HALF_OFFSETS)
        require(witnesses == HALF_WITNESSES[kind], f"{kind}: incorrect reference witnesses")
        for bn in (64, 128):
            actual = output(root, f"{kind}-bn{bn}.f16", 2, HALF_GUARD, report)
            if actual != base:
                first = next(i for i, (a, b) in enumerate(zip(actual, base)) if a != b) // 2
                raise ValueError(f"{kind} BN{bn}: first bit mismatch at output {first}")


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
    parser.add_argument("collection", type=Path)
    args = parser.parse_args()
    try:
        phase(args.collection, "preflight")
        hashes = {}
        gufo(args.collection, hashes)
        maximum = mxfp4(args.collection, hashes)
    except (OSError, ValueError, KeyError) as error:
        parser.exit(1, f"Qwen Q4 fixture review failed: {error}\n")
    print(json.dumps({
        "passed": True,
        "gufo_bit_exact_elements_per_arm": ELEMENTS,
        "mxfp4_max_absolute_error": maximum,
        "artifact_sha256": hashes,
    }, sort_keys=True))


if __name__ == "__main__":
    main()
