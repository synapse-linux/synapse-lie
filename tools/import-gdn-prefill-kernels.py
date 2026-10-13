#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Restore/check the complete pinned prefill body, including its register prefetch.

Source equality only. Guard and GGUF tiled-head adaptations are explicitly reversible;
the prepared head/SM dispatch stays unchanged. No numerical acceptance.
"""
from pathlib import Path
import argparse
import hashlib
import json

PIN = '17c73e189f5e6a5304cda7ea37f086f9c49b4788'
SOURCE = 'third_party/tensorfold-v061-path/src/tensorfold/cuda/kernels/gdn_prefill.cu'
SHA = 'd0f75d39d5436305d4433f5d825d818432918950aa5a234422eece7485d1bb57'
DEST = 'kernels/cuda/gdn_prefill.cu'
PREVIOUS = '0bd14e578e60fc798cae9f7ca636a05bc15221fc649d7e7b31d9c78f0ae79c82'
HEADER = '''// SPDX-License-Identifier: MIT AND Apache-2.0
// Complete numerical body: TensorFold 17c73e189f5e6a5304cda7ea37f086f9c49b4788,
// src/tensorfold/cuda/kernels/gdn_prefill.cu, Apache-2.0.
// License: third_party/tensorfold-v061-path/LICENSE.
// Prefetch, explicit FMA/reduction order and shared alignment stay original.
// Existing C ABI wrappers below are first-party MIT.
#include "gdn_internal.cuh"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <type_traits>

namespace {
'''
END = '} // namespace\n'
CHANGES = (
    ("head / (hv / hk)", "convention == LIE_GDN_GGUF_TILED ? head % hk : head / (hv / hk)"),
    ('template <typename QK, int ROWS, int STEPS>\n__global__',
     'template <typename QK, int ROWS, int STEPS, bool GUARDED>\n__global__'),
    ('float* __restrict__ last, __nv_bfloat16* __restrict__ y, int W, int hk, int hv) {',
     'float* __restrict__ last, __nv_bfloat16* __restrict__ y, int W, int hk, int hv, const unsigned* guard,unsigned convention) {\n    if constexpr (GUARDED) { if (*guard) return; }'),
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument('--write', action='store_true', help='Replace only the exact recorded preceding port')
    a = p.parse_args()
    raw = (a.root / SOURCE).read_bytes()
    if digest(raw) != SHA:
        raise SystemExit('Original prefill identity differs')
    source = raw.decode()
    original = source[source.index('namespace {') + len('namespace {'):source.index('template <typename QK, int ROWS>\nvoid launch')]
    guarded = original
    for before, after in CHANGES:
        if guarded.count(before) != 1:
            raise SystemExit('Original prefill signature occurs other than once')
        guarded = guarded.replace(before, after)
    target = a.root / DEST
    if a.write:
        previous = target.read_bytes()
        if digest(previous) != PREVIOUS:
            raise SystemExit('Preceding prefill identity differs; preserve current work')
        wrappers = previous.decode().split('} // namespace\n', 1)[1]
        target.write_text(HEADER + guarded + END + wrappers)
    native = target.read_text()
    if not native.startswith(HEADER + guarded + END):
        raise SystemExit('Complete original prefill body differs beyond guards and explicit GGUF tiled-head adaptation')
    wrappers = native[len(HEADER + guarded + END):]
    if 'chain_kernel<float,ROWS,32,GUARDED>' not in wrappers or 'dim3(a->nv,128/ROWS),2*ROWS' not in wrappers:
        raise SystemExit('Prepared prefill launch geometry differs')
    if wrappers.count('a->nv>=a->launch.sms') != 2 or wrappers.count('launch<128,') != 2 or wrappers.count('launch<64,') != 2:
        raise SystemExit('Original head/SM dispatch differs')
    flags = (a.root / 'CMakeLists.txt').read_text()
    if 'target_compile_options(lie_cuda_gdn PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3;--fmad=false>)' not in flags:
        raise SystemExit('Original prefill contraction flags differ')
    restored = guarded
    for before, after in reversed(CHANGES):
        restored = restored.replace(after, before)
    if restored != original:
        raise SystemExit('Original prefill reconstruction differs')
    print(json.dumps({'exit_code': 0, 'scope': 'Complete source/launch fidelity only; no numerical model or GPU acceptance',
                      'upstream_pin': PIN, 'upstream_path': SOURCE, 'upstream_sha256': SHA,
                      'original_body_sha256': digest(original.encode()), 'native_sha256': digest(native.encode()),
                      'complete_body_equal_after_documented_adaptations': True, 'prefetch_complete': True,
                      'guard_changes': 2, 'native_key_instantiation': 'F32 (existing C17 Qwen frontend)',
                      'original_bf16_template_retained_but_not_selected': True, 'gpu_qualified': False}, sort_keys=True))


if __name__ == '__main__':
    main()
