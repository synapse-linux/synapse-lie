# SPDX-License-Identifier: MIT
"""Prove selected HC tiled MMA A/B/C coordinates against pinned TensorFold.

This is a source/ISA coordinate proof, not execution of the CUDA kernels.
It covers the selected affine4/group32 text HC down and up/mix geometry.
"""

from __future__ import annotations

import hashlib
import json
import re
import struct
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    "original_qmm": (
        "third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/qmm.py",
        "772123811351485844054504ecd27c3398cef8d043420c000b16b26d3a986e11",
    ),
    "native_hc": (
        "kernels/cuda/hc_tiled.cuh",
        "317ad9fcb39d5a54c2475d395444b36be5ac194fe3fbe7529e32d9af89ad0b9e",
    ),
    "native_pipeline": (
        "kernels/cuda/qmm_tiled_pipeline.cuh",
        "dfeb4c4e26700ded8557aea16f35e23acdbbcd7601d1957239a565629bcc331b",
    ),
    "original_down_ptx": (
        "evidence/hc-original-cache-fb01c3af/NX37FRQIIEO3T5AYZ5SOHGXCU6GI6ULLV2J3BS5CTC36DPB37W7Q/_qmm_hcdown.ptx",
        "349a9264d1286261206413328af19895a2b8116745f7e05691522a2f3df7bb9c",
    ),
    "original_up_ptx": (
        "evidence/hc-original-cache-fb01c3af/C7LHVYKWOHHL4LAN2ZB2SQM2XNWS52T6HKSJXYEEXSQ4X5QOSIQA/_qmm_upmix.ptx",
        "ade1d473c0fa3fa4c487ede9f12eacb3a1af1d5e27b8cfc8756c3aebcc4e920b",
    ),
    "original_down_ttgir": (
        "evidence/hc-original-cache-fb01c3af/NX37FRQIIEO3T5AYZ5SOHGXCU6GI6ULLV2J3BS5CTC36DPB37W7Q/_qmm_hcdown.ttgir",
        "20955df68e74b1089c7faeb17e45568a2406f36885966e38a1b4336c03d18e60",
    ),
    "original_up_ttgir": (
        "evidence/hc-original-cache-fb01c3af/C7LHVYKWOHHL4LAN2ZB2SQM2XNWS52T6HKSJXYEEXSQ4X5QOSIQA/_qmm_upmix.ttgir",
        "d064ac18d6bab9770894618e0988b2296319d819231ec8bb62431c98d4cd26ec",
    ),
    "native_operand": (
        "kernels/cuda/qmm_tiled_operand.cuh",
        "8cfcca5651fa07bd788e0593c908f9d65bf9b55c28014844729f97d73628be5b",
    ),
    "native_frag": (
        "kernels/cuda/qmm_frag.cuh",
        "7d34ab1356f8062c26c154be12ea6b8e7b591785df48db6fa32af38a1cb5baf0",
    ),
}


def check(ok: bool, message: str) -> None:
    if not ok:
        raise AssertionError(message)


def read_pinned_sources() -> dict[str, str]:
    content: dict[str, str] = {}
    for label, (name, digest) in SOURCES.items():
        raw = (ROOT / name).read_bytes()
        check(hashlib.sha256(raw).hexdigest() == digest, f"changed source: {name}")
        content[label] = raw.decode()
    anchors = {
        "original_qmm": (
            "return tl.reshape(q, (ROWS, 32)).to(tl.bfloat16)",
            "p = tl.dot(x, tl.trans(q))",
            "for j in tl.static_range(GPI):",
            "for jj in tl.static_range(GPI):",
        ),
        "native_hc": (
            "using Ring=qmm_tiled_pipeline::DirectDotRing<3,GPI>;",
            "qmm_tiled_operand::prepare_group_shared(",
            "qmm_tiled_operand::dot_group(operands,dot);",
            "lie_bf16_vector::store_shared4(normalized+row*32+swz<4>(row,first/8)*8+first%8,bits);",
            "const unsigned row=warp*4+(lane>>3),ch=lane&7u;",
            "p+row*64+swz<4>(row,ch/2)*16+(ch&1u)*8,act,active && row<a.rows);",
            "const bool active=position<PER;",
            "const bool active=position<KG;",
            "Ring::wait_pair<3>();",
            "Ring::wait_pair<2>();",
            "qmm_tiled_pipeline::copy4_zero(p+X_BYTES+word_byte,words,active);",
            "else prefetch(next);",
        ),
        "native_pipeline": (
            "qmm_frag::wait<(ENTRIES-GPI)*COMMITS_PER_GROUP>();",
            "cp.async.ca.shared.global [%0], [%1], 4, %2;",
        ),
        "original_down_ttgir": (
            "%acc_198 = arith.cmpi slt, %acc_175, %c3_i32",
            "ttg.async_wait %hv_178, %sc_180, %words_184, %hv_188, %sc_190, %words_194 {num = 6 : i32}",
        ),
        "original_up_ttgir": (
            "%acc_397 = arith.cmpi slt, %acc_383, %c3_i32",
            "ttg.async_wait %words_386, %x_388, %words_391, %x_393 {num = 4 : i32}",
        ),
        "native_operand": (
            "b0=adjacent(k16?words.z:words.x,shift);",
            "b1=adjacent(k16?words.w:words.y,shift);",
            "unsigned short *column=tile+(lane>>2)*32+2*(lane&3);",
            "const unsigned short *provider=tile+(lane&7)*32+(lane>>3)*8;",
            "qmm_frag::ldmatrix4(loaded,provider);",
            "const int row=(lane&7)+((lane>>3)&1)*8,ch=k16*2+(lane>>4);",
            "qmm_frag::ldmatrix4(operands.ar[k16],x+row*64+qmm_frag::swz<4>(row,ch)*16);",
        ),
        "native_frag": (
            "ldmatrix.sync.aligned.m8n8.x4.shared.b16",
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
        ),
    }
    for label, parts in anchors.items():
        for part in parts:
            check(part in content[label], f"missing source anchor {label}: {part}")
    for label in ("original_down_ptx", "original_up_ptx"):
        check("st.shared.b16" in content[label] and
              "ldmatrix.sync.aligned.m8n8.x4.shared.b16" in content[label],
              f"original B shared transport missing: {label}")
    return content


def verify_async_schedule(ptx: str, commits_per_group: int, allowance: int) -> dict[str, object]:
    first_wait = re.search(r"cp\.async\.wait_group\s+(\d+)", ptx)
    check(first_wait is not None, "missing original prologue wait")
    check(int(first_wait.group(1)) == allowance, "original prologue wait allowance")
    prologue_commits = ptx[:first_wait.start()].count("cp.async.commit_group")
    check(prologue_commits == 4 * commits_per_group, "original prologue commit count")
    queue = [group for group in range(4) for _ in range(commits_per_group)]
    for pair in range(5):
        keep = 2 * commits_per_group
        retired, queue = queue[:-keep], queue[-keep:]
        expected = [group for group in (pair * 2, pair * 2 + 1)
                    for _ in range(commits_per_group)]
        check(retired == expected, f"async pair {pair} retires wrong groups")
        for group in (pair * 2 + 4, pair * 2 + 5):
            queue.extend([group] * commits_per_group)
    check(queue == [group for group in range(10, 14)
                    for _ in range(commits_per_group)], "masked tail queue")
    return {"prologue_commits": prologue_commits, "wait_per_pair": allowance,
            "pairs": 5, "masked_future_groups": [10, 11, 12, 13],
            "final_wait": 0}


def swizzle(row: int, chunk: int) -> int:
    return chunk ^ (row % 4)


def put(stage: list[tuple[int, int] | None], index: int, label: tuple[int, int]) -> None:
    check(0 <= index < 512 and stage[index] is None, f"A shared collision: {index}")
    stage[index] = label


def a_stage(kind: str, group: int) -> list[tuple[int, int]]:
    stage: list[tuple[int, int] | None] = [None] * 512
    if kind == "down":
        # Each of 128 threads writes four BF16 values from the rounded x tile.
        for tid in range(128):
            warp, lane = divmod(tid, 32)
            row, first = warp * 4 + lane // 8, (lane % 8) * 4
            for i in range(4):
                index = row * 32 + swizzle(row, first // 8) * 8 + first % 8 + i
                put(stage, index, (row, group * 32 + first + i))
    else:
        # Original blocked2: 128 lanes, four adjacent BF16 values per lane.
        for tid in range(128):
            warp, lane = divmod(tid, 32)
            row, segment = warp * 4 + lane // 8, lane % 8
            chunk, half = divmod(segment, 2)
            for i in range(4):
                index = row * 32 + swizzle(row, chunk) * 8 + half * 4 + i
                put(stage, index, (row, group * 32 + segment * 4 + i))
    check(all(label is not None for label in stage), f"{kind} A tile has holes")
    return [label for label in stage if label is not None]


def verify_a(kind: str) -> tuple[int, int]:
    providers = values = 0
    for group in range(10):
        stage = a_stage(kind, group)
        for warp in range(4):
            for k16 in range(2):
                # PTX ldmatrix.x4: eight lanes provide row addresses for each
                # of four 8x8 matrices, two M halves by two K halves.
                for provider in range(32):
                    row = (provider % 8) + ((provider // 8) % 2) * 8
                    chunk = k16 * 2 + provider // 16
                    base = row * 32 + swizzle(row, chunk) * 8
                    for i in range(8):
                        check(stage[base + i] == (row, group * 32 + chunk * 8 + i),
                              f"{kind} provider g{group}/w{warp}/k{k16}/lane{provider}")
                        providers += 1
                # PTX MMA m16n8k16 A fragments: lane/4 selects M, lane%4
                # selects two adjacent K values; registers span M+8/K+8.
                for lane in range(32):
                    for register in range(4):
                        row = lane // 4 + (register % 2) * 8
                        chunk = k16 * 2 + register // 2
                        for i in range(2):
                            col = (lane % 4) * 2 + i
                            index = row * 32 + swizzle(row, chunk) * 8 + col
                            expected = (row, group * 32 + k16 * 16 +
                                        (register // 2) * 8 + col)
                            check(stage[index] == expected,
                                  f"{kind} A g{group}/w{warp}/k{k16}/lane{lane}/r{register}")
                            values += 1
    return providers, values


def verify_b(kind: str) -> int:
    values = 0
    streams = range(4) if kind == "upmix" else range(1)
    repetitions = range(1) if kind == "upmix" else range(2)
    for group in range(10):
        covered: set[tuple[int, int]] = set()
        for stream in streams:
            for warp in range(4):
                for repetition in repetitions:
                    for lane in range(32):
                        local_column = warp * 8 + repetition * 32 + lane // 4
                        column = stream * 2560 + local_column if kind == "upmix" else local_column
                        for k16 in range(2):
                            for register in range(2):
                                word = k16 * 2 + register  # x/y or z/w
                                for half in range(2):
                                    nibble = 2 * (lane % 4) + half
                                    channel = k16 * 16 + register * 8 + nibble
                                    check((word, nibble) == divmod(channel, 8),
                                          f"{kind} B word/nibble g{group}/w{warp}/lane{lane}")
                                    # Original _deq uses shifts 0,4,..28 on
                                    # each of four words before reshaping to32.
                                    packed = sum((((column * 7 + group * 5 + word * 3 +
                                                    offset * 11) & 15) << (4 * offset))
                                                 for offset in range(8))
                                    native = (packed >> ((lane % 4) * 8 + half * 4)) & 15
                                    original = (packed >> (4 * (channel % 8))) & 15
                                    check(native == original,
                                          f"{kind} B nibble g{group}/w{warp}/lane{lane}")
                                    label = column, channel
                                    check(label not in covered, f"{kind} duplicate B {label}")
                                    covered.add(label)
                                    values += 1
        columns = (128 if kind == "upmix" else 64)
        check(len(covered) == columns * 32, f"{kind} B group{group} incomplete")
    return values


def verify_b_shared(kind: str) -> int:
    """Each raw nibble has one B shared producer and one ldmatrix consumer."""
    total = 0
    streams = range(4) if kind == "upmix" else range(1)
    repetitions = range(1) if kind == "upmix" else range(2)
    for group in range(10):
        for stream in streams:
            for warp in range(4):
                for repetition in repetitions:
                    stage = [None] * (8 * 32)
                    column_base = stream * 2560 + warp * 8 + repetition * 32
                    for lane in range(32):
                        column = lane // 4
                        for k16 in range(2):
                            for word in range(2):
                                for half in range(2):
                                    channel = k16 * 16 + word * 8 + 2 * (lane % 4) + half
                                    index = column * 32 + channel
                                    check(stage[index] is None, f"{kind} B shared collision")
                                    stage[index] = (column_base + column, group * 32 + channel)
                    check(all(value is not None for value in stage), f"{kind} B shared hole")
                    for lane in range(32):
                        provider = (lane % 8) * 32 + (lane // 8) * 8
                        check(provider % 8 == 0, f"{kind} B provider alignment")
                        for register in range(4):
                            for half in range(2):
                                index = (lane // 4) * 32 + register * 8 + 2 * (lane % 4) + half
                                expected = (column_base + lane // 4,
                                            group * 32 + register * 8 + 2 * (lane % 4) + half)
                                check(stage[index] == expected, f"{kind} B ldmatrix register")
                                total += 1
    return total


def verify_bf16_nibbles() -> int:
    """The native 128+q minus 128 producer and original integer cast agree."""
    def bits(value: float) -> int:
        return struct.unpack("<I", struct.pack("<f", value))[0] >> 16

    for q in range(16):
        original = bits(float(q))
        native = bits(float(128 + q) - 128.0)
        check(native == original, f"BF16 nibble {q}")
    return 16


def verify_c(kind: str) -> int:
    outputs: set[tuple[int, int]] = set()
    streams = range(4) if kind == "upmix" else range(1)
    repetitions = range(1) if kind == "upmix" else range(2)
    for stream in streams:
        for warp in range(4):
            for repetition in repetitions:
                for lane in range(32):
                    for register in range(4):
                        row = lane // 4 + (register // 2) * 8
                        column = (stream * 2560 if kind == "upmix" else 0) + \
                                 warp * 8 + repetition * 32 + (lane % 4) * 2 + register % 2
                        label = row, column
                        check(label not in outputs, f"{kind} duplicate output: {label}")
                        outputs.add(label)
    width = 32 * (4 if kind == "upmix" else 2)
    expected = {(row, col) for row in range(16) for col in range(width)} if kind == "down" else {
        (row, stream * 2560 + col)
        for stream in range(4) for row in range(16) for col in range(32)
    }
    check(outputs == expected, f"{kind} C output coverage")
    return len(outputs)


def main() -> None:
    content = read_pinned_sources()
    down_providers, down_a = verify_a("down")
    up_providers, up_a = verify_a("upmix")
    result = {
        "schema": "synapse-lie.hc-tiled-mma-coordinates.v2",
        "source_sha256": {label: digest for label, (_, digest) in SOURCES.items()},
        "scope": "selected affine4/group32 D2560/S4 BM16 HC down/upmix, groups 0..9, four warps",
        "source": "TensorFold qmm.py _deq and _qmm_hcdown/_qmm_upmix",
        "isa": "ldmatrix.x4 and mma.m16n8k16 BF16 fragment coordinates",
        "exact_bf16_nibbles": verify_bf16_nibbles(),
        "down": {"a_shared_values_per_group": 512, "a_provider_values": down_providers,
                 "a_operand_values": down_a, "b_operand_values": verify_b("down"),
                 "b_shared_register_values": verify_b_shared("down"),
                 "unique_c_outputs": verify_c("down")},
        "upmix": {"a_shared_values_per_group": 512, "a_provider_values": up_providers,
                  "a_operand_values": up_a, "b_operand_values": verify_b("upmix"),
                  "b_shared_register_values": verify_b_shared("upmix"),
                  "unique_c_outputs": verify_c("upmix")},
        "async_schedule": {
            "down": verify_async_schedule(content["original_down_ptx"], 3, 6),
            "upmix": verify_async_schedule(content["original_up_ptx"], 2, 4),
        },
        "limits": "symbolic source/ISA mapping only; no installed CUDA register bits, actual async scheduling, arithmetic, faults or performance",
    }
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
