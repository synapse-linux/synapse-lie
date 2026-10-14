# SPDX-License-Identifier: MIT
"""Exhaustive selected KV8 shared-address audit for pinned TensorFold/LIE artifacts.

The formulas on the original side are transcribed from the named PTX register
chains in the receipt. The native side follows attention.cu. Artifact hashes
make the comparison fail closed when either side changes. This does not inspect
the values in registers or prove numerical equivalence.
"""

from __future__ import annotations

from collections import Counter
import hashlib
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
INPUTS = {
    "original_ptx": (
        ROOT / "evidence/attention-ptx-f61688ac-r1/original/_chunks.ptx",
        "23a1377df1c8f8ac72f97ef34e128913b5e838c9897da5686a6a895583cd06ff",
    ),
    "native_ptx": (
        ROOT / "evidence/mlx-attention-build-4f63be95-r1/selected-kv8-storage.ptx",
        "c431b1adef33ef995e5b100da6f7a45ffe682afa086cb652af55ba722fdc3cb9",
    ),
    "native_source": (
        ROOT / "kernels/cuda/attention.cu",
        "c715d88f1aff1ec81a0622258d403379cce885db6d5bf0cb177eecd85f3dadf2",
    ),
}


def check(condition: bool, message: str) -> None:
    if not condition:
        raise RuntimeError(message)


def original_k_write(t: int) -> int:
    # _chunks.ptx: r115..r119, r255..r258.
    r115 = (t << 6) & 7680
    r117 = (t & 7) << 4
    return (r115 | r117) ^ (t & 112)


def original_k_read(t: int) -> int:
    # _chunks.ptx: r120..r127, r34..r37.
    r120 = (t & 7) << 10
    r121 = (t & 96) << 2
    r123 = (t << 1) & 48
    return (((((t & 7) << 4) | r121) ^ r123) | r120)


def original_v_write(t: int) -> int:
    # _chunks.ptx: r128..r139, r291..r322.
    r128 = (t << 1) & 28
    r132 = 544 if t & 16 else 0
    r135 = (t & 64) >> 1
    r136 = ((t & 1) << 6) | ((t & 32) << 2)
    return ((r132 | r128) ^ r135) | r136


def original_v_read(t: int) -> int:
    # _chunks.ptx: r170..r176, r38..r53.
    r171 = (t << 9) & 15360
    r114 = (t & 3) << 5
    r172 = t & 92
    r173 = (t & 32) << 3
    return ((r171 | r114) ^ r172) | r173


def native_k_write(t: int) -> int:
    return ((((t << 6) & 7680) | ((t & 7) << 4)) ^ (t & 112))


def native_k_read(t: int) -> int:
    return ((t & 7) << 10) | ((((t & 7) << 4) | ((t & 96) << 2)) ^ ((t << 1) & 48))


def native_v_write(t: int) -> int:
    return (((((544 if t & 16 else 0) | ((t << 1) & 28)) ^ ((t & 64) >> 1))
             | ((t & 1) << 6) | ((t & 32) << 2)))


def native_v_read(t: int) -> int:
    return (((((t << 9) & 15360) | ((t & 3) << 5)) ^ (t & 92)) | ((t & 32) << 3))


def original_scale_addresses(t: int) -> tuple[int, int, int, int]:
    # _chunks.ptx: r109/r220, r110/r31, r111..r113/r32, r27/r33.
    scale_write = (t & 127) << 3
    k_read = (t << 2) & 496
    v_store = (((t << 2) & 384) | (t << 4)) & 496
    v_read = (t & 3) << 5
    return scale_write, k_read, v_store, v_read


def native_scale_addresses(t: int) -> tuple[int, int, int, int]:
    # attention.cu: shared_scale4, ks[2], shared_scale_matrix, vs[2][8].
    return (t * 8, (t << 2) & 496,
            (((t << 2) & 384) | (t << 4)) & 496, (t & 3) * 32)


def add_bytes(counter: Counter[int], address: int, width: int) -> None:
    counter.update(range(address, address + width))


def main() -> None:
    hashes: dict[str, str] = {}
    for name, (path, expected) in INPUTS.items():
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        check(actual == expected, f"{name} changed: {actual}")
        hashes[name] = actual

    k_writes: Counter[int] = Counter()
    v_writes: Counter[int] = Counter()
    v_reads: Counter[int] = Counter()
    checks = 0
    for t in range(128):
        check(original_k_write(t) == native_k_write(t), f"K write lane {t}")
        check(original_k_read(t) == native_k_read(t), f"K read lane {t}")
        check(original_v_write(t) == native_v_write(t), f"V write lane {t}")
        check(original_v_read(t) == native_v_read(t), f"V read lane {t}")
        checks += 4

        # Compare the independent original PTX and C-source scale formulas.
        original_scales = original_scale_addresses(t)
        native_scales = native_scale_addresses(t)
        for name, original, native in zip(
            ("K scale store", "K scale read", "V scale store", "V scale read"),
            original_scales, native_scales,
        ):
            check(original == native, f"{name} lane {t}")
        check(original_scales[1] + 512 + 16 <= 1024, f"K scale read bound lane {t}")
        check(original_scales[2] + 16 <= 512, f"V scale store bound lane {t}")
        check(original_scales[3] + 400 + 16 <= 512, f"V scale read bound lane {t}")
        checks += 4

        kw = native_k_write(t)
        for _pass in range(2):
            for row in range(4):
                add_bytes(k_writes, kw + row * 128, 16)

        vw = native_v_write(t)
        for parity in range(2):
            for low in range(8):
                for high in range(2):
                    original_addr = (original_v_write(t) ^ (parity * 64 + low * 4)) + parity * 1024 + low * 2048 + high * 256
                    native_addr = (vw ^ (parity * 64 + low * 4)) + parity * 1024 + low * 2048 + high * 256
                    check(original_addr == native_addr, f"V store lane {t} parity {parity} low {low} high {high}")
                    add_bytes(v_writes, native_addr, 4)
                    checks += 1

        vr = native_v_read(t)
        for j in range(8):
            original_at = original_v_read(t) ^ (j * 4)
            native_at = vr ^ (j * 4)
            check(original_at == native_at, f"V read lane {t} vector {j}")
            for address in (native_at, native_at + 128,
                            (native_at ^ 32) + 512, (native_at ^ 32) + 640):
                add_bytes(v_reads, address, 4)
            checks += 1

    check(k_writes == Counter({x: 2 for x in range(8192)}), "K pass coverage")
    check(v_writes == Counter({x: 1 for x in range(16384)}), "V writer coverage")
    check(v_reads == Counter({x: 1 for x in range(16384)}), "V reader coverage")
    print(json.dumps({
        "scope": "selected TensorFold v0.6.1/LIE KV8 shared-address transport; no register-value or numerical claim",
        "inputs_sha256": hashes,
        "lanes": 128,
        "address_checks": checks,
        "k_writer_bytes_per_pass": 8192,
        "k_writer_passes": 2,
        "v_writer_bytes_once": 16384,
        "v_reader_bytes_once": 16384,
        "v_writer_reader_bytes_equal": True,
        "result": "pass",
    }, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
