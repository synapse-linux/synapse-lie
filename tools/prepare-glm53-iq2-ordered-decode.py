#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Overlay the pinned Gufo IQ2 vector dot with LIE's ordered packed signs."""

import argparse
import hashlib
import json
from pathlib import Path


OLD_SIGNS = """        const uint32_t signs = unpack_ksigns(aux32 >> (7 * k0 / 2));

        const int signs0 = __vcmpne4(signs & 0x08040201, 0);
        const int grid0 = __vsub4(grid_pos.x ^ signs0, signs0);
        const int u0 = get_int_b4(bq8_1[iqs/2].qs, k0 + 0);
        sumi = ggml_hip_dp4a(grid0, u0, sumi);

        const int signs1 = __vcmpne4(signs & 0x80402010, 0);
        const int grid1 = __vsub4(grid_pos.y ^ signs1, signs1);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, k0 + 1);
        sumi = ggml_hip_dp4a(grid1, u1, sumi);"""
NEW_SIGNS = """        // Complete IQ2 sign parity, then expand four signs per packed word.
        // Original nonzero magnitudes cannot carry into a neighboring byte.
        const uint32_t sign7 = (aux32 >> (7 * k0 / 2)) & 127u;
        const uint32_t signs = sign7 | ((__popc(sign7) & 1u) << 7u);
        const uint32_t add0 = ((signs & 15u) * 0x00204081u) & 0x01010101u;
        const uint32_t add1 = ((signs >> 4u) * 0x00204081u) & 0x01010101u;
        const int grid0 = static_cast<int>((grid_pos.x ^ (add0 * 255u)) + add0);
        const int u0 = get_int_b4(bq8_1[iqs/2].qs, k0 + 0);
        sumi = ggml_hip_dp4a(grid0, u0, sumi);

        const int grid1 = static_cast<int>((grid_pos.y ^ (add1 * 255u)) + add1);
        const int u1 = get_int_b4(bq8_1[iqs/2].qs, k0 + 1);
        sumi = ggml_hip_dp4a(grid1, u1, sumi);"""
OLD_SCALE = """    const int ls = aux32 >> 27 | 1; // (scale * 2 + 1)
    const float d = __half2float(bq2->d) * __low2float(bq8_1[iqs/2].ds);
    // IQ2's eighths are fractional. Integer division discards live values.
    return d * (static_cast<float>(sumi * ls) * 0.125f);"""
NEW_SCALE = """    const int ls = aux32 >> 27 | 1; // (scale * 2 + 1)
    // Preserve the reference's Q8/8 then weight-scale rounding under fast-math.
    const float scaled8 = __low2float(bq8_1[iqs/2].ds) * 0.125f;
    float d;
    asm("v_mul_f32 %0, %1, %2" : "=v"(d)
        : "v"(scaled8), "v"(__half2float(bq2->d)));
    return d * static_cast<float>(sumi * ls);"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    expected = json.loads(args.manifest.read_text())["files"]["vecdotq.hpp"]
    data = args.source.read_bytes()
    if digest(data) != expected:
        raise ValueError("pinned Gufo vecdotq.hpp source hash changed")
    original = data.decode()
    start = original.index("static __device__ __forceinline__ float vec_dot_iq2_xxs_q8_1(")
    end = original.index("#define VDR_IQ2_XS_Q8_1_MMVQ", start)
    body = original[start:end]
    for before, after in ((OLD_SIGNS, NEW_SIGNS), (OLD_SCALE, NEW_SCALE)):
        if body.count(before) != 1:
            raise ValueError("unexpected IQ2_XXS vector dot source shape")
        body = body.replace(before, after)
    changed = original[:start] + body + original[end:]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(changed)
    print(json.dumps({"source_sha256": expected,
                      "overlay_sha256": digest(changed.encode()),
                      "only_iq2_xxs_vector_dot_changed": True}))


if __name__ == "__main__":
    main()
