# SPDX-License-Identifier: MIT
"""Follow selected KV8 Q/P coordinates into all MMA A operand registers.

Q's vector writer and reader and P's stmatrix.x4 writer/vector reader use the
address formulas already checked against original _chunks.ptx. Each symbolic
BF16 value carries its original (head, dimension/key) coordinate. This checks
operand selection and ordering, not BF16 bit values or arithmetic.
"""

from __future__ import annotations

import hashlib
import json

from verify_attention_kv8_qp_addresses import (
    ATTENTION_PY,
    INPUTS,
    ROOT,
    check,
    native_p_read,
    native_p_write,
    native_q_read,
    native_q_write,
    original_p_read,
    original_p_write,
    original_q_read,
    original_q_write,
)


ADDRESS_VERIFIER = (
    ROOT / "tools/verify_attention_kv8_qp_addresses.py",
    "c6f0719067091df38b8f73db627c461aeef0646b5d086b955dc0d125ed4e5031",
)

Coordinate = tuple[int, int]


def put(arena: list[Coordinate | None], byte: int, value: Coordinate, stage: str) -> None:
    check(byte % 2 == 0 and 0 <= byte < len(arena) * 2,
          f"{stage} out of bounds or misaligned: {byte}")
    index = byte // 2
    check(arena[index] is None, f"{stage} collision at byte {byte}")
    arena[index] = value


def get(arena: list[Coordinate | None], byte: int, stage: str) -> Coordinate:
    check(byte % 2 == 0 and 0 <= byte < len(arena) * 2,
          f"{stage} out of bounds or misaligned: {byte}")
    value = arena[byte // 2]
    check(value is not None, f"{stage} uninitialized at byte {byte}")
    return value


def q_coordinates() -> tuple[int, int]:
    # q points 8 KiB beyond the shared arena's base. Keep addresses absolute
    # so they are directly comparable to the original PTX register chains.
    shared: list[Coordinate | None] = [None] * (24576 // 2)
    for t in range(128):
        warp, lane = divmod(t, 32)
        for slot in range(4):
            address = native_q_write(t, slot)
            check(address == original_q_write(t, slot), "Q PTX/source writer")
            head = warp + slot * 4
            for d in range(8):
                # TensorFold _chunk masks gg >= G=12 to zero.
                label = (head, lane * 8 + d) if head < 12 else (-1, -1)
                put(shared, address + 2 * d, label, "Q producer")
    check(all(value is not None for value in shared[16384 // 2:]),
          "Q producer did not cover all 16 padded heads")

    comparisons = padded = 0
    for t in range(128):
        lane = t & 31
        head_base, u = lane // 4, lane & 3
        for step in range(16):
            group, odd = divmod(step, 2)
            for register in range(4):
                upper_row = register & 1
                sector = register // 2
                address = native_q_read(t, group, sector, upper_row)
                check(address == original_q_read(t, group, sector, upper_row),
                      "Q PTX/source reader")
                for pair in range(2):
                    head = head_base + 8 * upper_row
                    dimension = 32 * group + 4 * u + 2 * odd + 16 * sector + pair
                    actual = get(shared, address + 4 * odd + 2 * pair, "Q A register")
                    expected = (head, dimension) if head < 12 else (-1, -1)
                    check(actual == expected,
                          f"Q A lane={t} step={step} reg={register} pair={pair}: {actual} != {expected}")
                    comparisons += 1
                    padded += head >= 12
    return comparisons, padded


def p_coordinates() -> tuple[int, int]:
    # Four 8x8 B16 matrices per warp. PTX stmatrix.x4 obtains each matrix's
    # eight row addresses from the matching eight-lane group. Each four-lane
    # group contributes one pair per thread to a complete 16-byte row.
    shared: list[Coordinate | None] = [None] * (2048 // 2)
    for warp in range(4):
        for matrix in range(4):
            for row_in_matrix in range(8):
                lender = warp * 32 + matrix * 8 + row_in_matrix
                address = native_p_write(lender)
                check(address == original_p_write(lender), "P PTX/source writer")
                check(address % 16 == 0, "P stmatrix row alignment")
                for u in range(4):
                    # attention.cu packs s[0][0:2], s[0][2:4],
                    # s[1][0:2], s[1][2:4] as the four source registers.
                    head = row_in_matrix + 8 * (matrix & 1)
                    for pair in range(2):
                        key = warp * 8 + (matrix // 2) * 32 + 2 * u + pair
                        put(shared, address + 4 * u + 2 * pair,
                            (head, key), "P stmatrix producer")
    check(all(value is not None for value in shared),
          "P stmatrix producer did not cover the 2 KiB tile")

    comparisons = 0
    for t in range(128):
        lane = t & 31
        head_base, u = lane // 4, lane & 3
        for step in range(4):
            group, odd = divmod(step, 2)
            for register in range(4):
                upper_row = register & 1
                sector = register // 2
                address = native_p_read(t, group, sector, upper_row)
                check(address == original_p_read(t, group, sector, upper_row),
                      "P PTX/source reader")
                for pair in range(2):
                    head = head_base + 8 * upper_row
                    key = 32 * group + 4 * u + 2 * odd + 16 * sector + pair
                    actual = get(shared, address + 4 * odd + 2 * pair, "P A register")
                    expected = (head, key)
                    check(actual == expected,
                          f"P A lane={t} step={step} reg={register} pair={pair}: {actual} != {expected}")
                    comparisons += 1
    return comparisons, len(shared)


def main() -> None:
    hashes = {}
    for name, (path, expected) in (INPUTS | {
        "attention_py": ATTENTION_PY,
        "address_verifier": ADDRESS_VERIFIER,
    }).items():
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        check(actual == expected, f"{name} changed: {actual}")
        hashes[name] = actual
    q_count, padded_count = q_coordinates()
    p_count, p_cells = p_coordinates()
    print(json.dumps({
        "scope": "selected KV8 Q and P symbolic MMA A operand coordinates across all 128 lanes",
        "input_sha256": hashes,
        "q_operand_coordinates": q_count,
        "q_masked_zero_coordinates": padded_count,
        "p_operand_coordinates": p_count,
        "p_stmatrix_bf16_cells_once": p_cells,
        "ptx_fragment_semantics": "https://docs.nvidia.com/cuda/parallel-thread-execution/#warp-level-matrix-store-instruction-stmatrix",
        "limitations": "Pinned source/PTX geometry and documented stmatrix fragment mapping; no actual GPU register bits, arithmetic, fault or performance claim",
        "result": "pass",
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
