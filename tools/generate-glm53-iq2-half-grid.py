#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Derive the lossless F16 high-byte IQ2 table from LIE's pinned GGUF grid."""

import argparse
from pathlib import Path
import re
import struct


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "src/models/glm53/iq2_grid.inc"
OUTPUT = ROOT / "src/models/glm53/iq2_half_high.inc"


def generate() -> str:
    source = SOURCE.read_text(encoding="utf-8")
    match = re.search(r"glm_iq2_grid\[256\]\s*=\s*\{(.*?)\};", source, re.S)
    if match is None:
        raise ValueError("Pinned GLM IQ2 grid is missing")
    grid = [int(value, 16) for value in re.findall(r"0x[0-9a-fA-F]+", match[1])]
    if len(grid) != 256:
        raise ValueError("Pinned GLM IQ2 grid must contain 256 entries")
    high_bits = {8: 0x48, 25: 0x4E, 43: 0x51}
    encoded = []
    for word in grid:
        magnitudes = [(word >> (8 * lane)) & 0xFF for lane in range(8)]
        if any(value not in high_bits for value in magnitudes):
            raise ValueError("Unexpected IQ2 magnitude in pinned grid")
        encoded.append(sum(high_bits[value] << (8 * lane)
                           for lane, value in enumerate(magnitudes)))
        for sign in range(128):
            signs = sign | ((sign.bit_count() & 1) << 7)
            for lane, value in enumerate(magnitudes):
                negative = bool(signs & (1 << lane))
                byte = high_bits[value] ^ (0x80 if negative else 0)
                low = (0x00, 0x60, 0x40, 0x00)[byte & 3]
                expected = int.from_bytes(
                    struct.pack("<e", -value if negative else value), "little")
                if (byte << 8) | low != expected:
                    raise ValueError("IQ2 signed half bits differ")
    lines = [
        "// SPDX-License-Identifier: MIT",
        "// Copyright (c) 2026 The ds4.c authors",
        "// Copyright (c) 2023-2026 The ggml authors",
        "// Generated from iq2_grid.inc by tools/generate-glm53-iq2-half-grid.py.",
        "// Each byte is the high byte of the exact F16 magnitude 8, 25 or 43.",
        "static const __device__ std::uint64_t glm_iq2_half_high_grid[256] = {",
    ]
    for start in range(0, 256, 4):
        lines.append("    " + ", ".join(f"0x{value:016x}ULL"
                                       for value in encoded[start:start + 4]) + ",")
    lines.append("};")
    return "\n".join(lines) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    rendered = generate()
    if args.check:
        if OUTPUT.read_text(encoding="utf-8") != rendered:
            raise SystemExit("Derived GLM IQ2 high-byte table is stale")
    else:
        OUTPUT.write_text(rendered, encoding="utf-8")


if __name__ == "__main__":
    main()
