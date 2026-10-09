# SPDX-License-Identifier: MIT
"""Prove the selected KV8 K/V MMA inputs carry the intended code and scale.

This is a symbolic source/layout check for one pinned SM121 specialization.
Each input byte or F16 scale is tagged with its logical (key, dimension/group)
coordinate, transported through the shared-memory formulas, then checked at
the native MMA B-register pairs against TensorFold's dequant_group_8 indices.
No GPU arithmetic or performance is simulated.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from verify_attention_kv8_transport import (
    INPUTS,
    ROOT,
    check,
    native_k_read,
    native_k_write,
    native_scale_addresses,
    native_v_read,
    native_v_write,
)


ORIGINALS = {
    "attention_py": (
        ROOT / "third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/attention.py",
        "ab41744715725efb604a95be94c02ed5699e3dcb0148e5c1909ec8db1fa84692",
    ),
    "kvquant_py": (
        ROOT / "third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/kvquant.py",
        "b893b9841117629f3e6f37eb9e3c3994242bf8d3476657f7cc6885d3bb6c8123",
    ),
}


def put(arena: list[tuple[int, int] | None], address: int,
        value: tuple[int, int], stage: str) -> None:
    check(0 <= address < len(arena), f"{stage} out of bounds at {address}")
    check(arena[address] is None, f"{stage} collision at {address}")
    arena[address] = value


def get(arena: list[tuple[int, int] | None], address: int,
        stage: str) -> tuple[int, int]:
    check(0 <= address < len(arena), f"{stage} out of bounds at {address}")
    value = arena[address]
    check(value is not None, f"{stage} uninitialized at {address}")
    return value


def check_k_codes() -> int:
    count = 0
    for part_pass in range(2):
        shared: list[tuple[int, int] | None] = [None] * 8192
        for t in range(128):
            # quantized_code_inputs: row = t/16 + 8*i, column = 16*(t%16).
            for i in range(4):
                row = part_pass * 32 + t // 16 + 8 * i
                column = 16 * (t & 15)
                address = native_k_write(t) + i * 128
                for byte in range(16):
                    put(shared, address + byte, (row, column + byte), "K writer")
        check(all(value is not None for value in shared), "K shared hole")

        for t in range(128):
            warp, lane = divmod(t, 32)
            group, u = divmod(lane, 4)
            for sector in range(2):
                for half in range(2):
                    # PTX ldmatrix.x4: each returned word takes one row from
                    # the corresponding eight-lane address group, with this
                    # lane's two adjacent B16 pairs at byte offset 4*u.
                    registers = []
                    for matrix in range(4):
                        source_lane = warp * 32 + matrix * 8 + group
                        address = (native_k_read(source_lane) ^ (sector * 64)) + half * 512 + u * 4
                        registers.append(tuple(get(shared, address + b, "K matrix") for b in range(4)))
                    base_group = half * 4 + sector * 2
                    for part in range(2):
                        for odd in range(2):
                            step = (base_group + part) * 2 + odd
                            x, y = registers[part * 2:part * 2 + 2]
                            actual = (x[odd * 2], x[odd * 2 + 1],
                                      y[odd * 2], y[odd * 2 + 1])
                            dimension = 32 * (step // 2) + 4 * u + 2 * (step & 1)
                            key = warp * 8 + part_pass * 32 + group
                            expected = ((key, dimension), (key, dimension + 1),
                                        (key, dimension + 16), (key, dimension + 17))
                            check(actual == expected,
                                  f"K B-register lane={t} pass={part_pass} step={step}: {actual} != {expected}")
                            count += 4
    return count


def check_k_scales() -> int:
    shared: list[tuple[int, int] | None] = [None] * 512
    for t in range(128):
        address = native_scale_addresses(t)[0] // 2
        for group in range(4):
            put(shared, address + group, (t // 2, 4 * (t & 1) + group), "K scale writer")
    check(all(value is not None for value in shared), "K scale shared hole")
    count = 0
    for t in range(128):
        warp, lane = divmod(t, 32)
        group = lane // 4
        for part_pass in range(2):
            address = (native_scale_addresses(t)[1] + part_pass * 512) // 2
            for scale_group in range(8):
                actual = get(shared, address + scale_group, "K scale read")
                expected = (warp * 8 + part_pass * 32 + group, scale_group)
                check(actual == expected,
                      f"K scale lane={t} pass={part_pass} group={scale_group}: {actual} != {expected}")
                count += 1
    return count


def check_v_codes() -> int:
    shared: list[tuple[int, int] | None] = [None] * 16384
    for t in range(128):
        for parity in range(2):
            for low in range(8):
                for high in range(2):
                    column = low + high * 8
                    address = ((native_v_write(t) ^ (parity * 64 + low * 4))
                               + parity * 1024 + low * 2048 + high * 256)
                    for row in range(4):
                        key = t // 16 + 8 * (parity + row * 2)
                        dimension = 16 * (t & 15) + column
                        put(shared, address + row, (key, dimension), "V writer")
    check(all(value is not None for value in shared), "V shared hole")

    count = 0
    for t in range(128):
        warp, lane = divmod(t, 32)
        group, u = divmod(lane, 4)
        for j in range(8):
            address = native_v_read(t) ^ (j * 4)
            words = [tuple(get(shared, a + b, "V raw read") for b in range(4))
                     for a in (address, address + 128,
                               (address ^ 32) + 512, (address ^ 32) + 640)]
            for step in range(4):
                for part in range(2):
                    x, y = words[(step & 1)::2][:2]
                    byte = part + (step // 2) * 2
                    actual = (x[byte], y[byte])
                    key = 32 * (step // 2) + 4 * u + 2 * (step & 1) + 16 * part
                    dimension = j * 32 + warp * 8 + group
                    expected = ((key, dimension), (key + 1, dimension))
                    check(actual == expected,
                          f"V B-register lane={t} j={j} step={step} part={part}: {actual} != {expected}")
                    count += 2
    return count


def check_v_scales() -> int:
    count = 0
    for part_pass in range(2):
        shared: list[tuple[int, int] | None] = [None] * 256
        for t in range(128):
            warp, lane = divmod(t, 32)
            # PTX stmatrix.x1: lanes 0..7 lend eight row starts; each of
            # 32 lanes contributes two adjacent F16s at its row/column.
            row_start = native_scale_addresses(warp * 32 + lane // 4)[2]
            address = (row_start + (lane & 3) * 4) // 2
            for b in range(2):
                put(shared, address + b,
                    (t // 2, 4 * (t & 1) + part_pass * 2 + b), "V scale matrix")
        check(all(value is not None for value in shared), "V scale shared hole")

        for t in range(128):
            u = t & 3
            for step in range(4):
                for part in range(2):
                    scale_index = (step // 2) * 4 + part * 2 + (step & 1)
                    address = (native_scale_addresses(t)[3]
                               + (scale_index // 2) * 128 + (scale_index & 1) * 16) // 2
                    values = tuple(get(shared, address + i, "V scale vector") for i in range(8))
                    for j in range(8):
                        if ((j // 2) & 1) != part_pass:
                            continue
                        word = 2 if j & 4 else 0
                        actual = (values[word + (j & 1)], values[word + 4 + (j & 1)])
                        key = 32 * (step // 2) + 4 * u + 2 * (step & 1) + 16 * part
                        expected = ((key, j), (key + 1, j))
                        check(actual == expected,
                              f"V scale lane={t} j={j} step={step} part={part}: {actual} != {expected}")
                        count += 2
    return count


def main() -> None:
    hashes = {}
    for name, (path, expected) in (INPUTS | ORIGINALS).items():
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        check(actual == expected, f"{name} changed: {actual}")
        hashes[name] = actual
    counts = {
        "k_code_coordinates": check_k_codes(),
        "k_scale_coordinates": check_k_scales(),
        "v_code_coordinates": check_v_codes(),
        "v_scale_coordinates": check_v_scales(),
    }
    print(json.dumps({
        "scope": "selected KV8 MMA B inputs: symbolic code/scale coordinates across all 128 lanes",
        "input_sha256": hashes,
        "coordinate_checks": counts,
        "limitations": "Pinned source/PTX geometry and NVIDIA PTX fragment semantics; no compiled-register-value, GPU arithmetic, fault, or performance claim",
        "result": "pass",
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
