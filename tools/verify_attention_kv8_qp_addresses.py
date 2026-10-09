# SPDX-License-Identifier: MIT
"""Check selected KV8 Q/P shared addresses against pinned original PTX.

The original formulas below come from the named register chains in the
retained _chunks.ptx. The native formulas follow attention.cu's kv8_index,
Q writer, stmatrix P address and vector Q/P reader. The check is address-only:
it does not infer stmatrix register values or GPU arithmetic.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json

from verify_attention_kv8_transport import INPUTS, ROOT, check


ATTENTION_PY = (
    ROOT / "third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/attention.py",
    "ab41744715725efb604a95be94c02ed5699e3dcb0148e5c1909ec8db1fa84692",
)


def kv8_index(width: int, row: int, col: int) -> int:
    return row * width + (col ^ ((row & 3) << 4))


def original_q_write(t: int, head_slot: int) -> int:
    # _chunks.ptx r101/r102/r104/r89..r92: four 16-byte stores at +2 KiB.
    return 16384 + (((t & 127) << 4) ^ (t & 96)) + head_slot * 2048


def native_q_write(t: int, head_slot: int) -> int:
    warp, lane = divmod(t, 32)
    return 16384 + 2 * kv8_index(256, warp + head_slot * 4, lane * 8)


def original_q_read(t: int, group: int, sector: int, upper_row: int) -> int:
    # _chunks.ptx r192..r198/r54..r57. Vector pairs at +128-byte K64 panels;
    # x/y of each v2.b32 supply the two adjacent K16 visits.
    r195 = ((t & 28) << 7) | ((t & 15) << 3)
    return (16384 + (4096 if upper_row else 0) +
            (r195 ^ ((group & 1) * 64) ^ (sector * 32)) + (group // 2) * 128)


def native_q_read(t: int, group: int, sector: int, upper_row: int) -> int:
    lane = t & 31
    row = lane // 4 + (8 if upper_row else 0)
    col = group * 32 + (lane & 3) * 4 + sector * 16
    return 16384 + 2 * kv8_index(256, row, col)


def original_p_write(t: int) -> int:
    # _chunks.ptx r203..r208/r59, stmatrix.x4 at line 3893.
    r203 = (t & 15) << 7
    r204 = (t & 96) >> 1
    r205 = (t & 16) << 2
    r114 = (t & 3) << 5
    return r203 + ((r204 | r205) ^ r114)


def native_p_write(t: int) -> int:
    warp, lane = divmod(t, 32)
    return 2 * kv8_index(64, lane & 15, warp * 8 + (lane // 16) * 32)


def original_p_read(t: int, group: int, sector: int, upper_row: int) -> int:
    # _chunks.ptx r192/r194/r209..r213/r60..r63, vector loads after stmatrix.
    r194 = (t & 15) << 3
    r209 = (t & 28) << 5
    r210 = r194 | r209
    return (r210 ^ (group * 64) ^ (sector * 32)) + (1024 if upper_row else 0)


def native_p_read(t: int, group: int, sector: int, upper_row: int) -> int:
    lane = t & 31
    row = lane // 4 + (8 if upper_row else 0)
    col = group * 32 + (lane & 3) * 4 + sector * 16
    return 2 * kv8_index(64, row, col)


def main() -> None:
    inputs = INPUTS | {"attention_py": ATTENTION_PY}
    hashes = {}
    for name, (path, expected) in inputs.items():
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        check(actual == expected, f"{name} changed: {actual}")
        hashes[name] = actual

    counts = Counter()
    q_writes: Counter[int] = Counter()
    q_reads: Counter[int] = Counter()
    p_reads: Counter[int] = Counter()
    for t in range(128):
        for slot in range(4):
            original = original_q_write(t, slot)
            native = native_q_write(t, slot)
            check(original == native, f"Q store lane={t} slot={slot}: {original} != {native}")
            q_writes.update(range(native, native + 16))
            counts["q_store_addresses"] += 1
        for group in range(8):
            for sector in range(2):
                for upper_row in range(2):
                    original = original_q_read(t, group, sector, upper_row)
                    native = native_q_read(t, group, sector, upper_row)
                    check(original == native,
                          f"Q read lane={t} group={group} sector={sector} row={upper_row}: {original} != {native}")
                    q_reads.update(range(native, native + 8))
                    counts["q_read_addresses"] += 1

        original = original_p_write(t)
        native = native_p_write(t)
        check(original == native, f"P stmatrix lane={t}: {original} != {native}")
        counts["p_store_addresses"] += 1
        for group in range(2):
            for sector in range(2):
                for upper_row in range(2):
                    original = original_p_read(t, group, sector, upper_row)
                    native = native_p_read(t, group, sector, upper_row)
                    check(original == native,
                          f"P read lane={t} group={group} sector={sector} row={upper_row}: {original} != {native}")
                    p_reads.update(range(native, native + 8))
                    counts["p_read_addresses"] += 1

    check(q_writes == Counter({address: 1 for address in range(16384, 24576)}),
          "Q producer must fill the 8 KiB shared tile exactly once")
    check(set(q_reads) == set(q_writes), "Q reader must cover the complete Q tile")
    check(set(p_reads) == set(range(2048)), "P reader must cover the complete P tile")
    check(set(original_p_write(t) for t in range(128)) ==
          set(native_p_write(t) for t in range(128)), "P store row-address set")
    print(json.dumps({
        "scope": "selected KV8 Q/P shared producer and MMA A-reader addresses for all 128 lanes",
        "input_sha256": hashes,
        "address_checks": dict(sorted(counts.items())),
        "q_writer_bytes_once": len(q_writes),
        "q_reader_bytes_covered": len(q_reads),
        "p_reader_bytes_covered": len(p_reads),
        "limitations": "Original PTX and native source address formulas, with native PTX identity pinned; no stmatrix register-value, GPU arithmetic, fault or throughput claim",
        "result": "pass",
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
