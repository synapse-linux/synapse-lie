# SPDX-License-Identifier: MIT
"""Check the selected MLX router's shared and MMAv2 coordinate mapping.

This follows source-level cp.async, ldmatrix.x4 and mma operand coordinates;
it does not execute the CUDA kernel or establish numerical/performance parity.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUTS = {
    "original_moe": (
        "third_party/tensorfold-v061-path/src/tensorfold/cuda/moe.py",
        "32c16689dad01b7e10ba8b6a80bec24ad856406c3ee2c13da9f3600f89319e7e",
    ),
    "native_moe": (
        "kernels/cuda/moe.cu",
        "9335fcfe5387d71502256c548868cb5131a01bd9e7f6242f45342a3908dd123b",
    ),
    "original_generated_receipt": (
        "docs/benchmarks/2026-10-09/router-original-ttgir-ptx-readonly.json",
        "17933511eb7bf4a63f1ff17beea79ee83772e4bda1da958c8dac7dcf6e7538e6",
    ),
}
SHAPES = ((16, 32, 256, 1, 4, 4), (32, 64, 64, 1, 4, 3),
          (64, 64, 64, 2, 2, 3), (128, 64, 64, 2, 2, 3))
PTX_ISA = "https://docs.nvidia.com/cuda/parallel-thread-execution/index.html"


def check(value: bool, message: str) -> None:
    if not value:
        raise AssertionError(message)


def pin_sources() -> dict[str, str]:
    result = {}
    for name, (relative, expected) in INPUTS.items():
        raw = (ROOT / relative).read_bytes()
        actual = hashlib.sha256(raw).hexdigest()
        check(actual == expected, f"{name} changed: {actual}")
        result[name] = actual
    original = (ROOT / INPUTS["original_moe"][0]).read_text()
    native = (ROOT / INPUTS["native_moe"][0]).read_text()
    for fragment in ("acc = tl.zeros((BM, BLOCK_E), dtype=tl.float32)",
                     "acc = tl.dot(x, tl.trans(w), acc)",
                     "for b in (16, 32, 64, 128)"):
        check(fragment in original, f"original anchor missing: {fragment}")
    for fragment in (
        "return row*BK+(col^((row&7u)*8u));",
        "for (unsigned i=tid*8;i<BM*BK;i+=128*8)",
        "for (unsigned i=tid*8;i<BN*BK;i+=128*8)",
        "bool valid=r<rows && c<k;",
        "bool valid=r<n && c<k;",
        "matrix4(af[kk][m],a+shared_index<BK>(r,c));",
        "matrix4(values,b+shared_index<BK>(r,c));",
        "bf[kk+1][nt][0]=values[2];bf[kk+1][nt][1]=values[3];",
        "mma(acc[m][nt],af[kk][m][0],af[kk][m][1],af[kk][m][2],af[kk][m][3],bf[kk][nt][0],bf[kk][nt][1]);",
        "if (r+8*h<rows && c<n)",
        "if (r+8*h<rows && c+1<n)",
    ):
        check(fragment in native, f"native anchor missing: {fragment}")
    receipt = json.loads((ROOT / INPUTS["original_generated_receipt"][0]).read_text())
    check(receipt["original_moe_sha256_local_and_cache_source"] == result["original_moe"],
          "original cache/source identity")
    check(receipt["native_moe_sha256"] == result["native_moe"],
          "native source/receipt identity")
    check(receipt["common_generated_layout"]["ptx_operand_load"] ==
          "ldmatrix.sync.aligned.m8n8.x4.shared.b16", "original ldmatrix shape")
    check(receipt["common_generated_layout"]["ptx_mma"] ==
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32", "original MMA shape")
    for shape, generated in zip(SHAPES, receipt["specializations"], strict=True):
        bm, bn, bk, wm, wn, stages = shape
        check((generated["bm"], generated["bn"], generated["bk"]) == (bm, bn, bk),
              "original tile shape")
        check(generated["mma_warps_mn"] == [wm, wn], "original warp grid")
        check(generated["shared_bytes"] == (stages - 1) * (bm + bn) * bk * 2,
              "original shared size")
        check(generated["ptx_wait_group"] == 2 * (stages - 2),
              "original wait allowance")
    return result


def shared_index(row: int, col: int, bk: int) -> int:
    return row * bk + (col ^ ((row & 7) * 8))


def stage(rows: int, bk: int) -> list[tuple[int, int]]:
    """One 16-byte cp.async per lane/iteration, with Triton's shared swizzle."""
    arena: list[tuple[int, int] | None] = [None] * (rows * bk)
    for tid in range(128):
        for first in range(tid * 8, rows * bk, 128 * 8):
            row, col = divmod(first, bk)
            check(col % 8 == 0, "cp.async sector alignment")
            address = shared_index(row, col, bk)
            for half in range(8):
                at = address + half
                check(0 <= at < len(arena) and arena[at] is None,
                      f"shared write collision/out of bounds: {at}")
                arena[at] = (row, col + half)
    check(all(cell is not None for cell in arena), "shared stage has holes")
    return [cell for cell in arena if cell is not None]


def read(arena: list[tuple[int, int]], row: int, col: int, bk: int) -> tuple[int, int]:
    return arena[shared_index(row, col, bk)]


def verify_shape(shape: tuple[int, int, int, int, int, int]) -> dict[str, int]:
    bm, bn, bk, wm, wn, stages = shape
    check(wm * wn == 4 and bm % (16 * wm) == 0 and bn % (8 * wn) == 0,
          "invalid selected warp geometry")
    check(2560 % bk == 0, "selected D has a K tail")
    a, b = stage(bm, bk), stage(bn, bk)
    rm, rn, rk = bm // (16 * wm), bn // (8 * wn), bk // 16
    a_values = b_values = provider_values = 0
    outputs: set[tuple[int, int]] = set()
    for warp in range(4):
        warp_m, warp_n = divmod(warp, wn)
        for m in range(rm):
            row_base = 16 * (m * wm + warp_m)
            for kk in range(rk):
                a_tile: set[tuple[int, int]] = set()
                for lane in range(32):
                    # Four 8x8 row-address providers for ldmatrix.x4.
                    row = row_base + (lane & 15)
                    col = 16 * kk + (lane // 16) * 8
                    for offset in range(8):
                        check(read(a, row, col + offset, bk) == (row, col + offset),
                              "A provider reads a different coordinate")
                        provider_values += 1
                    # x4 register order: M0K0, M8K0, M0K8, M8K8.
                    for reg in range(4):
                        row = row_base + lane // 4 + (reg & 1) * 8
                        for pair in range(2):
                            col = 16 * kk + (reg // 2) * 8 + 2 * (lane & 3) + pair
                            check(read(a, row, col, bk) == (row, col),
                                  "A MMA register contains another coordinate")
                            a_tile.add((row, col))
                            a_values += 1
                check(len(a_tile) == 16 * 16, "A MMA tile missing/duplicate cells")
            for nt in range(rn):
                col_base = 8 * (nt * wn + warp_n)
                for kk in range(0, rk, 2):
                    for lane in range(32):
                        # Four B matrices are N0/K0, N0/K8, N0/K16, N0/K24.
                        expert = col_base + (lane & 7)
                        col = 16 * kk + (lane // 8) * 8
                        for offset in range(8):
                            check(read(b, expert, col + offset, bk) ==
                                  (expert, col + offset), "B provider coordinate")
                            provider_values += 1
                for kk in range(rk):
                    b_tile: set[tuple[int, int]] = set()
                    for lane in range(32):
                        expert = col_base + lane // 4
                        for reg in range(2):
                            for pair in range(2):
                                col = 16 * kk + reg * 8 + 2 * (lane & 3) + pair
                                check(read(b, expert, col, bk) == (expert, col),
                                      "B MMA register contains another coordinate")
                                b_tile.add((expert, col))
                                b_values += 1
                    check(len(b_tile) == 8 * 16, "B MMA tile missing/duplicate cells")
                for lane in range(32):
                    group, pair = divmod(lane, 4)
                    for half in range(2):
                        for adjacent in range(2):
                            output = (row_base + group + 8 * half,
                                      col_base + 2 * pair + adjacent)
                            check(output not in outputs, f"duplicate output: {output}")
                            outputs.add(output)
    check(len(outputs) == bm * bn, "router tile output coverage")
    check(outputs == {(row, expert) for row in range(bm) for expert in range(bn)},
          "router output coordinates differ from original tl.dot")
    # The checkpoint has 512 routed experts and one shared-gate row. On its
    # final BN tile only expert 512 is live; cp.async zero-fills all other B
    # rows and the global store predicate publishes only expert 512.
    final_expert_base = 512
    final_live = [expert for expert in range(final_expert_base, final_expert_base + bn)
                  if expert < 513]
    check(final_live == [512], "selected final expert tile")
    return {"bm": bm, "bn": bn, "bk": bk, "wm": wm, "wn": wn,
            "stages": stages, "a_stage_cells": len(a), "b_stage_cells": len(b),
            "ldmatrix_provider_bf16_reads": provider_values,
            "a_mma_bf16_coordinates": a_values,
            "b_mma_bf16_coordinates": b_values,
            "output_coordinates_once": len(outputs),
            "final_expert_tile_live": len(final_live),
            "final_expert_tile_zero_filled_b_cells": (bn - len(final_live)) * bk,
            "ordered_k_steps_per_output": 2560 // 16}


def main() -> None:
    inputs = pin_sources()
    shapes = [verify_shape(shape) for shape in SHAPES]
    print(json.dumps({
        "scope": "selected MLX router source/ISA cp.async, ldmatrix.x4 and MMA coordinates",
        "verifier_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "ptx_isa": PTX_ISA,
        "input_sha256": inputs,
        "shapes": shapes,
        "result": "pass",
        "limitations": "Pinned source and original generated-shape receipt; no current native PTX/SASS, actual register bits, asynchronous timing, numerical values or throughput",
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
