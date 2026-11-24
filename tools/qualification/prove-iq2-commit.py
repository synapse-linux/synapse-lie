#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""CPU ownership/LUT proof only; no GPU race, numerics or performance claim."""
import argparse
import collections
import hashlib
import json
import re
import struct
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def table(path, name):
    source = path.read_text()
    start = source.index("{", source.index(name))
    stop = source.index("};", start)
    return [int(x, 16) for x in re.findall(r"0x[0-9a-fA-F]+", source[start:stop])]


def prove():
    grid = table(ROOT / "tools/qualification/iq2_oracle_grid.hpp", "grid[256]")
    high = table(ROOT / "kernels/hip/qwen_flash/routed.hpp", "kIq2HalfHighGrid[256]")
    signs = table(ROOT / "kernels/hip/qwen_flash/iq2_signs.hpp", "ksigns64[128]")
    assert len(grid) == len(high) == 256 and len(signs) == 128
    comparisons = wrong_sign = 0
    for code in range(256):
        for sign in range(128):
            parity = sign | ((sign.bit_count() & 1) << 7)
            for j in range(8):
                magnitude = (grid[code] >> (8 * j)) & 255
                expected = -magnitude if parity & (1 << j) else magnitude
                byte = ((high[code] >> (8 * j)) & 255) ^ ((signs[sign] >> (8 * j)) & 128)
                low = (0x00406000 >> (8 * (byte & 3))) & 255
                actual = struct.unpack("<e", struct.pack("<H", (byte << 8) | low))[0]
                assert actual == expected
                wrong_sign += (magnitude != expected)
                comparisons += 1
    # Compact plane has 128 rows x four uint4s. Each eight-byte slice is
    # independently identified by its original thread/group and slice number.
    def address(row, chunk, half):
        return ((row * 4) + (chunk ^ ((row >> 1) & 3))) * 16 + half * 8

    native = {}
    direct = {}
    wrong = {}
    native_stores = direct_stores = 0
    for tid in range(256):
        lane = tid & 31
        part = lane & 3
        for owner in range(4):
            peer = (tid & ~3) + owner
            assert peer // 32 == tid // 32
            at = address(peer >> 1, 2 * (peer & 1) + (part >> 1), part & 1)
            assert at not in native
            native[at] = (peer, part)
            native_stores += 1
        for chunk in range(2):
            # A single uint4 store covers two adjacent, naturally aligned slices.
            at = address(tid >> 1, 2 * (tid & 1) + chunk, 0)
            assert at % 16 == 0
            direct_stores += 1
            for half in range(2):
                assert at + half * 8 not in direct
                direct[at + half * 8] = (tid, chunk * 2 + half)
                wrong[at + half * 8] = (tid, chunk * 2 + (half ^ 1))
    assert native == direct and native != wrong
    assert sorted(native) == list(range(0, 8192, 8))
    assert native_stores == 1024 and direct_stores == 512
    # Decoded compact bytes are independent of the scale and row-live mask.
    # Both paths retain the literal original scale expression after publication.
    source = (ROOT / "kernels/hip/qwen_flash/routed.hpp").read_text()
    fixed = source[source.index("__global__ void RoutedIq2FixedBoundsKernel"):]
    commit = fixed[fixed.index("const auto commit_stage"):fixed.index("const auto compute_stage")]
    assert commit.count("__half2float(d) * float(2 * (group.y >> 28) + 1) * 0.125F") == 1
    assert commit.count("scale_bias = f_live[u] ? dm : 0U") == 1
    return dict(passed=True, CPU_fixture_only=True, GPU_used=False,
                magnitude_sign_checks=comparisons, ignored_sign_negative_mismatches=wrong_sign,
                compact_LDS_bytes=8192, unique_eight_byte_slices=len(native),
                native_eight_byte_source_stores=native_stores,
                candidate_sixteen_byte_source_stores=direct_stores,
                original_group_ownership_exact=True, wrong_slice_permutation_rejected=True,
                source_word_shuffles_removed_per_thread_stage=8,
                actual_instruction_changes_not_yet_verified=True,
                GPU_races_numerics_and_performance_not_proven=True,
                source_sha256=hashlib.sha256(source.encode()).hexdigest())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    result = prove()
    with args.output.open("x") as out:
        out.write(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result))
