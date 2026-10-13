#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Import/check the complete pinned original GDN tree and replay numerical body.

This is a source fidelity check, never GPU correctness/performance evidence.
Immutable guards and explicit GGUF tiled-head selection are documented adaptations.
"""
import argparse
import hashlib
import json
import re
from pathlib import Path

SOURCE = "third_party/tensorfold-v061-path/src/tensorfold/cuda/kernels/gdn.cu"
PIN = "17c73e189f5e6a5304cda7ea37f086f9c49b4788"
SOURCE_SHA256 = "06347072707ee342e4bc45b2f3e9d8fea2042802745c79fd7a038e3d15a1e6e9"
DESTINATION = "kernels/cuda/gdn_tree.cu"
HEADER = '''// SPDX-License-Identifier: MIT AND Apache-2.0
// Numerical body: TensorFold 17c73e189f5e6a5304cda7ea37f086f9c49b4788,
// src/tensorfold/cuda/kernels/gdn.cu, Apache-2.0.
// License: third_party/tensorfold-v061-path/LICENSE.
// Complete tree/replay body with immutable guards and GGUF tiled-head selection.
// The C ABI launch wrappers below are first-party MIT.
#include "lie/cuda_gdn_tree.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cstdio>

namespace lie_original_gdn_tree {
'''
END = "} // namespace lie_original_gdn_tree\n\n// First-party C ABI launch wrappers (MIT).\n"
CHANGES = (
    ("head / (hv / hk)", "convention == LIE_GDN_GGUF_TILED ? head % hk : head / (hv / hk)"),
    ("template <typename QK, int SLOTS, int R, int WARPS, bool CHAIN>\n__global__",
     "template <typename QK, int SLOTS, int R, int WARPS, bool CHAIN, bool GUARDED>\n__global__"),
    ("const long long* __restrict__ final_table) {",
     "const long long* __restrict__ final_table, const unsigned* guard,unsigned convention) {\n    if constexpr (GUARDED) { if (*guard) return; }"),
    ("template <typename QK, int R, int WARPS>\n__global__",
     "template <typename QK, int R, int WARPS, bool GUARDED>\n__global__"),
    ("const int* __restrict__ counts, int count_stride, float* __restrict__ out, int hk, int hv, int dv) {",
     "const int* __restrict__ counts, int count_stride, float* __restrict__ out, int hk, int hv, int dv, const unsigned* guard,unsigned convention) {\n    if constexpr (GUARDED) { if (*guard) return; }"),
)


def digest(value):
    return hashlib.sha256(value).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--write", action="store_true", help="Create the numerical file once; refuse overwrite")
    args = parser.parse_args()
    raw = (args.root / SOURCE).read_bytes()
    if digest(raw) != SOURCE_SHA256:
        raise SystemExit("Pinned original GDN source hash mismatch")
    text = raw.decode()
    marker = "template <typename QK, int SLOTS, int R, int WARPS, bool CHAIN>\nvoid launch_tree"
    original = text[text.index("namespace {") + len("namespace {"):text.index(marker)]
    guarded = original
    for old, new in CHANGES:
        if guarded.count(old) != (2 if old == "head / (hv / hk)" else 1):
            raise SystemExit("Original GDN signature occurs other than once")
        guarded = guarded.replace(old, new)
    expected = HEADER + guarded + END
    dest = args.root / DESTINATION
    if args.write:
        with dest.open("x") as file:
            file.write(expected)
    actual = dest.read_text()
    if not actual.startswith(expected):
        raise SystemExit("Complete original GDN numerical body differs beyond guards and explicit GGUF tiled-head adaptation")
    restored = guarded
    for old, new in reversed(CHANGES):
        restored = restored.replace(new, old)
    assert restored == original
    if not args.write:
        native = actual[len(expected):]
        branches = re.findall(r"(?:if\s*\(a->slots\s*(==|<=)\s*(\d+)\)\s*)?return TREE\((\d+), (\d+), (\d+), (true|false)\);", native)
        reference = re.findall(r"(if\s*\(slots\s*(==|<=)\s*(\d+)\)|else)\s+(TREE_?)\(([^)]+)\);", text)
        original_dispatch = []
        for _, op, threshold, macro, values in reference:
            parts = [value.strip() for value in values.split(",")]
            if macro == "TREE_":
                parts.append("false")
            original_dispatch.append((op, threshold, *parts))
        if len(original_dispatch) != 6 or branches != original_dispatch:
            raise SystemExit("Original GDN six-way dispatch differs")
        if "#define TREE_(S, R, W) TREE(S, R, W, false)" not in text:
            raise SystemExit("Original GDN dispatch macro differs")
        if "replay_kernel<QK, 8, 4, GUARDED>" not in native:
            raise SystemExit("Original GDN replay launch geometry differs")
        if not re.search(r"constexpr int R = 8, WARPS = 4;", text):
            raise SystemExit("Original GDN replay geometry changed")
        cmake = (args.root / "CMakeLists.txt").read_text()
        if not re.search(r"target_compile_options\(lie_cuda_gdn_tree PRIVATE \$<\$<COMPILE_LANGUAGE:CUDA>:-O3;--fmad=false>\)", cmake):
            raise SystemExit("Original GDN separate-operation rounding flags differ")
    report = {"exit_code": 0, "scope": "Complete numerical body source comparison only",
              "upstream_pin": PIN, "upstream_path": SOURCE, "upstream_sha256": SOURCE_SHA256,
              "original_body_sha256": digest(original.encode()),
              "guarded_body_sha256": digest(guarded.encode()), "complete_body_equal_after_documented_adaptations": True,
              "guard_additions": 4, "gpu_run": False, "numerical_qualified": False,
              "dispatch_verified_against_original": not args.write,
              "separate_operation_rounding_flags_verified": not args.write,
              "dispatch": [[0, 8, 4, True], [2, 4, 4, False], [4, 2, 4, False],
                           [8, 2, 4, False], [16, 2, 2, False], [32, 2, 1, False]],
              "destination_sha256": digest(actual.encode())}
    print(json.dumps(report, sort_keys=True))


if __name__ == "__main__":
    main()
