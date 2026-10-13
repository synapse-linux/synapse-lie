#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Add a narrow F16 Q4_K KDA store to the pinned, retained Gufo MMQ body."""

import argparse
import hashlib
import json
from pathlib import Path


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one pinned MMQ anchor: {old[:70]!r}")
    return source.replace(old, new, 1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    original = args.source.read_bytes()
    expected = json.loads(args.manifest.read_text())["files"]["mmq_kernel.inc"]
    if hashlib.sha256(original).hexdigest() != expected:
        raise ValueError("Pinned Qwen MMQ numerical source differs")
    source = original.decode()
    source = replace_once(source,
        "template<ggml_type type, int mmq_x, int mmq_y, bool need_check, bool sanitize_output>\n"
        "static __device__ __forceinline__ void mmq_write_back_mma(",
        "template<ggml_type type, int mmq_x, int mmq_y, bool need_check,\n"
        "         bool sanitize_output, bool kHalfOutput = false>\n"
        "static __device__ __forceinline__ void mmq_write_back_mma(")
    # Restrict the store rewrite to the WMMA write-back, leaving DP4A and
    # other quantizations' default specializations bit-for-bit unchanged.
    marker = "static __device__ __forceinline__ void mmq_write_back_mma("
    begin = source.index(marker)
    end = source.index("// ----------------------------------------------------------------", begin)
    body = source[begin:end]
    body = replace_once(body, "                    dst[dst_i] = u;\n",
        "                    if constexpr (kHalfOutput)\n"
        "                        reinterpret_cast<half *>(dst)[dst_i] = __float2half_rn(u);\n"
        "                    else\n"
        "                        dst[dst_i] = u;\n")
    source = source[:begin] + body + source[end:]
    source = replace_once(source,
        "    bool iq2_raw_stride16 = false>\n"
        "static __device__ __forceinline__ void mul_mat_q_process_tile(",
        "    bool iq2_raw_stride16 = false,\n"
        "    bool kHalfOutput = false>\n"
        "static __device__ __forceinline__ void mul_mat_q_process_tile(")
    source = replace_once(source,
        "mmq_write_back_mma<type, mmq_x, mmq_y, need_check, sanitize_output>;",
        "mmq_write_back_mma<type, mmq_x, mmq_y, need_check, sanitize_output, kHalfOutput>;")
    source = replace_once(source,
        "template <ggml_type type, int mmq_x, bool need_check, bool sanitize_output, bool iq2_raw_stride16 = false>\n"
        "#if defined(RDNA4)",
        "template <ggml_type type, int mmq_x, bool need_check, bool sanitize_output,\n"
        "          bool iq2_raw_stride16 = false, bool kHalfOutput = false>\n"
        "#if defined(RDNA4)")
    old = "mul_mat_q_process_tile<type, mmq_x, need_check, fixup, sanitize_output, iq2_raw_stride16>"
    if source.count(old) != 3:
        raise ValueError("Expected three pinned MMQ tile calls")
    source = source.replace(old, old[:-1] + ", kHalfOutput>")
    old = "dst + offset_dst, tmp_fixup, stride_row_x"
    new = "(kHalfOutput ? reinterpret_cast<float *>(reinterpret_cast<half *>(dst) + offset_dst) : dst + offset_dst), tmp_fixup, stride_row_x"
    if source.count(old) != 3:
        raise ValueError("Expected three pinned MMQ output offset calls")
    source = source.replace(old, new)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(source)


if __name__ == "__main__":
    main()
