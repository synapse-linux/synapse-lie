#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Score one captured MoE row against its 30 original GGUF slices. No model execution."""
from hashlib import sha256
import json
import math
from pathlib import Path
import struct
import sys

import numpy as np

from capture import unpack
from frontiers import read, require

HEADER = "dc461669bc8b70b86c9c4ca943aab71ea9efd0405fc404673e95f69cddff666f"
SHAPES = {"gate": (2560, 640, 512, 12), "up": (2560, 640, 512, 12),
          "down": (640, 2560, 512, 39)}
CODES = np.array([0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12], dtype="d")


def offsets(model):
    """The pinned header contains the whole tensor directory. Read no other weights."""
    raw = model.read(12 << 20)
    require(sha256(raw).hexdigest() == HEADER, "original Q4 header")
    require(struct.unpack_from("<4sIQQ", raw) == (b"GGUF", 3, 1256, 58), "GGUF")
    key = b"token_embd.weight"
    start = raw.index(struct.pack("<Q", len(key)) + key)
    directory = {}
    for _ in range(1256):
        size, = struct.unpack_from("<Q", raw, start)
        start += 8
        name = raw[start:start+size].decode()
        start += size
        rank, = struct.unpack_from("<I", raw, start)
        require(1 <= rank <= 4 and name not in directory, "tensor directory")
        directory[name] = struct.unpack_from("<" + "Q" * rank + "IQ", raw, start + 4)
        start += 16 + 8 * rank
    base = (start + 31) & -32
    result = {}
    for part, shape in SHAPES.items():
        *dims, position = directory[f"blk.0.ffn_{part}_exps.weight"]
        require(tuple(dims) == shape and position % 32 == 0, "tensor geometry")
        result[part] = base + position
    return result


def weight(model, offset, part, index, expected):
    size = 2560 * 20 * 17 if part == "down" else 640 * 10 * 144
    require(0 <= index < 512, "expert index")
    model.seek(offset + index * size)
    raw = model.read(size)
    require(len(raw) == size and sha256(raw).hexdigest() == expected, "expert slice " + part)
    return np.frombuffer(raw, dtype="u1")


def q4k(blocks):
    """Keep the original affine weights and the two half-rounded tile parameters."""
    b = blocks.reshape(-1, 144)
    d, dm = b[:, :4].copy().view("<f2").astype("d").T
    s = b[:, 4:16]
    scale = np.concatenate((s[:, :4] & 63, (s[:, 8:] & 15) | ((s[:, :4] >> 6) << 4)), axis=1)
    minimum = np.concatenate((s[:, 4:8] & 63, (s[:, 8:] >> 4) | ((s[:, 4:8] >> 6) << 4)), axis=1)
    codes = b[:, 16:].reshape(-1, 4, 32)
    q = np.stack((codes & 15, codes >> 4), axis=2).reshape(-1, 8, 32)
    step, offset = d[:, None] * scale, dm[:, None] * minimum
    raw = q * step[:, :, None] - offset[:, :, None]
    # load_tiles_q4_K and routed_wide_pair both narrow the affine parameters.
    # CodesToHalves then performs a half FMA for the wide pair only.
    step16, offset16 = (p.astype("e").astype("d") for p in (step, offset))
    rounded = q * step16[:, :, None] - offset16[:, :, None]
    return raw.reshape(-1, 256), rounded.reshape(-1, 256), offset16


def mxfp4(blocks):
    b = blocks.reshape(-1, 17)
    codes = np.concatenate((b[:, 1:] & 15, b[:, 1:] >> 4), axis=1)
    return np.ldexp(CODES[codes], b[:, :1].astype("i4") - 128)


def q8(values, mmq):
    """Model the two Q8_1 operand conversions, omitting kernel reduction order."""
    x = values.astype("f").reshape(-1, 32)
    maximum = np.max(np.abs(x), axis=1, keepdims=True)
    if mmq:
        inv = np.divide(127, maximum, where=maximum != 0, out=np.zeros_like(maximum))
        delta = np.divide(1, inv, where=inv != 0, out=np.zeros_like(inv))
        scaled = x * inv
    else:
        delta = maximum / 127
        scaled = np.divide(x, delta, where=delta != 0, out=np.zeros_like(x))
    # C roundf rounds halfway values away from zero.
    integral = np.copysign(np.floor(np.abs(scaled.astype("d")) + 0.5), scaled)
    return (integral * delta.astype("e").astype("d")).reshape(-1)


def dot(w, v):
    return np.sum(w * v, axis=1, dtype="d")


def scalar_row(raw, part, index):
    """Independent byte offsets, bit fields and scalar arithmetic for spot checks."""
    if part == "down":
        for i in range(20):
            start = (20 * index + i) * 17
            exponent = raw[start] - 127
            for col in range(32):
                nibble = raw[start + 1 + col % 16] >> (4 * (col // 16)) & 15
                level = (0, .5, 1, 1.5, 2, 3, 4, 6)[nibble & 7]
                yield math.ldexp(-level if nibble & 8 else level, exponent)
    else:
        for i in range(10):
            start = (10 * index + i) * 144
            d, dm = struct.unpack_from("<ee", raw, start)
            for j in range(8):
                a, b, c = raw[start + 4 + j % 4:start + 16:4]
                scale = a % 64 if j < 4 else (a // 64) * 16 + c % 16
                bias = b % 64 if j < 4 else (b // 64) * 16 + c // 16
                for col in range(32):
                    code = raw[start + 16 + 32 * (j // 2) + col]
                    yield d * scale * (code % 16 if j % 2 == 0 else code // 16) - dm * bias


def spot_check(slices, x, response):
    for part in SHAPES:
        raw = memoryview(slices[part])
        target = response[part]
        vector = response["middle"] if part == "down" else x
        for row in (0, len(target) // 2, len(target) - 1):
            total = math.fsum(a * b for a, b in zip(scalar_row(raw, part, row), vector, strict=True))
            require(math.isclose(total, target[row], rel_tol=1e-12, abs_tol=1e-13),
                    f"{part} scalar row {row}")


def gate_pair(blocks, x, half, quant):
    raw, rounded, minimum = q4k(blocks)
    w = raw.reshape(640, 2560)
    tile = rounded.reshape(640, 2560)
    # The affine correction uses the stored original block sum, not a dot of rounded codes.
    group = x.astype("f").reshape(-1, 8, 4)
    sums = group[:, :, 0] + group[:, :, 1] + group[:, :, 2] + group[:, :, 3]
    for step in (4, 2, 1):
        sums = sums[:, :step] + sums[:, step:]
    total = sums[:, 0].astype("e").astype("d")
    correction = quant.reshape(-1, 32).sum(axis=1) - total
    mmq = dot(tile, quant) + dot(minimum.reshape(640, -1), correction)
    return dot(w, x), mmq, dot(w, half), dot(tile.astype("e").astype("d"), half)


def swiglu(gate, up):
    return gate * up / (1 + np.exp(-gate))


def compare_row(base, wide, slot, slices):
    x = np.asarray(base["input"])
    half = np.asarray(wide["narrowed"])
    require(np.array_equal(half, x.astype("e")), "unexpected F16 input")
    quant = q8(x, True)
    gate, gq, gx, gh = gate_pair(slices["gate"], x, half, quant)
    up, uq, ux, uh = gate_pair(slices["up"], x, half, quant)
    weights = mxfp4(slices["down"]).reshape(2560, 640)

    def cut(row, name, size=640):
        return np.asarray(row[name][slot*size:(slot+1)*size])

    bg, bu, bm = (cut(base, key) for key in ("gate", "up", "middle"))
    wm = cut(wide, "half_middle")
    bd, wd = (cut(record, "down", 2560) for record in (base, wide))
    exact = swiglu(gate, up)
    reference = dot(weights, exact)
    base_inputs, wide_inputs = (dot(weights, mid) for mid in (bm, wm))
    projected_q8 = dot(weights, q8(bm, False))
    projected_half = dot(weights.astype("e").astype("d"), wm)
    # Counterfactuals change only the operand conversion before down.
    # No timing or device dispatch is inferred from these local products.
    base_half = dot(weights.astype("e").astype("d"), bm.astype("e").astype("d"))
    wide_q8 = dot(weights, q8(wm, False))
    # This decomposition is additive in vectors, not in their norms.
    response = {"gate": gate, "up": up, "middle": exact, "down": reference}
    spot_check(slices, x, response)
    differences = dict(
        gate_mmq=bg-gate, up_mmq=bu-up, gate_q8_residual=bg-gq, up_q8_residual=bu-uq,
        middle_base=bm-exact, middle_base_swiglu=bm-swiglu(bg, bu),
        middle_wide=wm-exact, middle_wide_x_rounding=swiglu(gx, ux)-exact,
        middle_wide_half_inputs=swiglu(gh, uh)-exact,
        middle_wide_fused_residual=wm-swiglu(gh, uh).astype("e").astype("d"),
        down_base=bd-reference, down_wide=wd-reference,
        down_base_from_middle=base_inputs-reference, down_wide_from_middle=wide_inputs-reference,
        down_base_kernel=bd-base_inputs, down_wide_kernel=wd-wide_inputs,
        down_base_after_q8=bd-projected_q8, down_wide_after_half=wd-projected_half,
        down_base_as_half=base_half-reference, down_wide_as_q8=wide_q8-reference,
        down_observed_difference=wd-bd)
    for arm in ("base", "wide"):
        require(np.allclose(differences["down_" + arm],
                            differences["down_" + arm + "_from_middle"] + differences["down_" + arm + "_kernel"],
                            rtol=0, atol=1e-14), "down decomposition")
    return response, differences


def center(values):
    return values - values.mean(axis=1, keepdims=True)


def measure(results):
    denom = {k: np.concatenate([r[0][k] for r in results]) for k in results[0][0]}
    stats = {}
    for name in results[0][1]:
        errors = np.concatenate([r[1][name] for r in results])
        ref = denom[name.split("_")[0]]
        norm = np.sum(ref**2)
        require(norm > 0 and np.isfinite(norm) and np.all(np.isfinite(errors)), name)
        # Center each expert independently so opposing slot biases cannot cancel.
        err0 = center(errors.reshape(len(results), -1))
        ref0 = center(ref.reshape(len(results), -1))
        norm0 = np.sum(ref0**2)
        require(norm0 > 0, "constant reference")
        stats[name] = dict(relative_l2=float(f"{np.sqrt(np.sum(errors**2)/norm):.9g}"),
                           centered_relative_l2=float(f"{np.sqrt(np.sum(err0**2)/norm0):.9g}"),
                           max_abs=float(f"{np.max(np.abs(errors)):.9g}"))
    return stats


def evaluate(directory, path):
    with path.open("rb") as model:
        positions = offsets(model)
        records = [unpack((directory / f"{n}.bin").read_bytes(), n == "trial") for n in ("base", "trial")]
        base, wide = records
        require(all(base[k] == wide[k] for k in ("ids", "hashes", "input")) and
                struct.pack("<2560f", *base["input"]) == struct.pack("<2560f", *wide["input"]),
                "incompatible expert input")
        results = []
        for slot, expert in enumerate(base["ids"]):
            slices = {part: weight(model, positions[part], part, expert, base["hashes"][3*slot+i])
                      for i, part in enumerate(SHAPES)}
            results.append(compare_row(base, wide, slot, slices))
    per_expert = [dict(expert=e, metrics=measure([r])) for e, r in zip(base["ids"], results, strict=True)]
    return dict(header=HEADER, per_expert=per_expert, aggregate=measure(results))


if __name__ == "__main__":
    print(json.dumps(evaluate(*map(Path, sys.argv[1:])), indent=2, sort_keys=True))
