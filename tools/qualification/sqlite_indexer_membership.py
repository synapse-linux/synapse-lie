# SPDX-License-Identifier: MIT
"""Independent host checks for the SQLite block 47 single-query captures."""
import ctypes
import ctypes.util
import math
import struct


def floats(raw, count):
    return struct.unpack(f'<{count}f', raw)


def block_order(scores):
    if any(not math.isfinite(x) or x < 0 for x in scores):
        raise ValueError("Expected finite, nonnegative indexer scores")
    return sorted(range(len(scores)), key=lambda b: (-scores[b], b))


def reference_selection(expanded, mask, reduced):
    if len(expanded) != len(mask) or len(mask) != len(reduced) or len(mask) < 5368:
        raise ValueError("Mismatched final-query lengths")
    if any(x != -math.inf for x in expanded[5368:]):
        raise ValueError("Reference padding must be masked")
    if any(x not in (0, 1) for x in mask + reduced) or any(mask[5368:] + reduced[5368:]):
        raise ValueError("Invalid visible cell")
    blocks = expanded[:5368:4]
    if any(tuple(expanded[i:i+4]) != (expanded[i],)*4 for i in range(0, 5368, 4)):
        raise ValueError("Expected repeated scores for pooled keys")
    ranked = block_order(blocks)
    visible = {i for i, x in enumerate(mask) if x}
    kept = {i for i, x in enumerate(reduced) if x}
    if kept != {b*4+j for b in ranked[:512] for j in range(4)} or not kept <= visible:
        raise ValueError("Reference mask disagrees with ranked blocks")
    if len(visible) != 2051:
        raise ValueError("Unexpected reference key count")
    return ranked, visible, kept


def native_selection(raw_scores, raw_mask):
    scores = floats(raw_scores, 1342)
    ranked = block_order(scores)
    words = struct.unpack('<42I', raw_mask)
    if words[-1] >> (1342 % 32):
        raise ValueError("Unexpected native padding bits")
    selected = {b for b in range(1342) if words[b//32] & (1 << (b % 32))}
    expected = set(ranked[:512])
    # Keep unexpected membership observable even when the count is correct.
    return scores, selected, dict(selected=len(selected),
                                  missing=sorted(expected-selected),
                                  unexpected=sorted(selected-expected))


def native_dot_check(raw_q, raw_keys, device_scores):
    query = floats(raw_q, 512)
    key_halves = struct.Struct('<128e')
    if len(raw_keys) != len(device_scores) * key_halves.size:
        raise ValueError("Invalid pooled-key extent")
    if not all(map(math.isfinite, query)) or not all(map(math.isfinite, device_scores)):
        raise ValueError("Nonfinite query or device score")
    # Fused binary32 matches the specified lane operation, including halfway cases.
    soname = ctypes.util.find_library('m')
    if not soname:
        raise RuntimeError("Host math library unavailable")
    libm = ctypes.CDLL(soname)
    fma = libm.fmaf
    fma.argtypes = (ctypes.c_float,) * 3
    fma.restype = ctypes.c_float
    f32 = ctypes.c_float
    mismatches = 0
    maximum = 0.0
    for b, key in enumerate(key_halves.iter_unpack(raw_keys)):
        if not all(map(math.isfinite, key)):
            raise ValueError("Nonfinite pooled key")
        total = 0.0
        for head in range(4):
            partial = [0.0] * 32
            for dim, value in enumerate(key):
                lane = dim % 32
                partial[lane] = fma(query[128*head+dim], value, partial[lane])
            for width in (16, 8, 4, 2, 1):
                for i in range(width):
                    partial[i] = f32(partial[i] + partial[i+width]).value
            total = f32(total + max(0.0, partial[0])).value
        delta = abs(total-device_scores[b])
        mismatches += int(delta != 0)
        maximum = max(maximum, delta)
    return dict(blocks=len(device_scores), differing_scores=mismatches, max_abs=maximum)
