#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Check the complete frozen original front/back body and C17 launch mapping.

Source fidelity only; no numerical GPU or model acceptance.
"""
from pathlib import Path
import argparse
import hashlib
import json

SOURCE = 'third_party/tensorfold-v061-path/src/tensorfold/families/qwen4_exp/cuda/gdn_io.cu'
DEST = 'kernels/cuda/gdn_multi_io.cu'
SHA = 'fd834e01a4cb181290312bdc02c753518044ce8cf419ac603beb5b13d1e2f63c'
CHANGES = (
    ('-expf(a_log[hv])', '(convention == LIE_GDN_GGUF_TILED ? a_log[hv] : -expf(a_log[hv]))', 1),
    ('template <int NK, int NV>', 'template <int NK, int NV, bool GUARDED>', 2),
    ('float* __restrict__ beta) {',
     'float* __restrict__ beta, const unsigned* guard,unsigned convention) {\n    if constexpr (GUARDED) { if (*guard) return; }', 1),
    ('float* __restrict__ xs) {',
     'float* __restrict__ xs, const unsigned* guard) {\n    if constexpr (GUARDED) { if (*guard) return; }', 1),
)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root', type=Path, default=Path(__file__).resolve().parents[1])
    a = p.parse_args()
    raw = (a.root / SOURCE).read_bytes()
    if digest(raw) != SHA:
        raise SystemExit('Original GDN IO identity differs')
    source = raw.decode()
    original = source[source.index('namespace {') + len('namespace {'):source.index('}  // namespace')]
    expected = original
    for before, after, count in CHANGES:
        if expected.count(before) != count:
            raise SystemExit('Original GDN IO signature count differs')
        expected = expected.replace(before, after)
    native = (a.root / DEST).read_text()
    start = 'namespace lie_original_gdn_io {\n'
    end = '} // namespace lie_original_gdn_io\n'
    if native.count(start) != 1 or native.count(end) != 1:
        raise SystemExit('Complete original GDN IO namespace boundary differs')
    body, wrappers = native.split(start, 1)[1].split(end, 1)
    if body != expected:
        raise SystemExit('Complete original GDN IO body differs beyond guards and explicit GGUF folded-A adaptation')
    restored = body
    for before, after, _ in reversed(CHANGES):
        restored = restored.replace(after, before)
    if restored != original:
        raise SystemExit('Original GDN IO reconstruction differs')
    if any(token in native for token in ('ATen', 'at::Tensor', 'torch::')):
        raise SystemExit('Upstream framework type crossed the numerical boundary')
    if 'front_kernel<NK, NV, GUARDED><<<dim3(a->rows, NK + NV), 128, 0, stream>>>' not in wrappers:
        raise SystemExit('Original front128-thread geometry differs')
    if 'back_kernel<NK, NV, GUARDED><<<dim3(a->rows, NV), 128, 0, stream>>>' not in wrappers:
        raise SystemExit('Original back128-thread geometry differs')
    for token in ('launch<16,48,true>', 'launch<16,48,false>', 'launch<8,24,true>', 'launch<8,24,false>'):
        if wrappers.count(token) != 1:
            raise SystemExit('Original24/48-head launch mapping differs')
    # Bind all operand mapping, device admission, error handling and prepare
    # code; an additive launch-side change also needs explicit requalification.
    if digest(wrappers.encode()) != WRAPPERS_SHA:
        raise SystemExit('C17 GDN IO launch/prepare wrapper identity differs')
    if digest(native.encode()) != '876fc858a7d7923022cdb31cb7c1d3be7cfa56297e87ab576a8ad3f1c6cabc69':
        raise SystemExit('Complete GDN IO numerical translation unit identity differs')
    flags = (a.root / 'CMakeLists.txt').read_text()
    if 'target_compile_options(lie_cuda_gdn_io PRIVATE $<$<COMPILE_LANGUAGE:CUDA>:-O3;--fmad=false>)' not in flags:
        raise SystemExit('Original GDN IO contraction flags differ')
    print(json.dumps(dict(exit_code=0, scope='Complete numerical source/launch fidelity only; no GPU or model acceptance',
        original_pin='17c73e189f5e6a5304cda7ea37f086f9c49b4788', original_sha256=SHA,
        original_body_sha256=digest(original.encode()), native_sha256=digest(native.encode()),
        complete_body_equal_after_documented_adaptations=True, immutable_guarded_kernels=2,
        heads=[24,48], gpu_threads_per_block=128, wrapper_sha256=WRAPPERS_SHA, gpu_qualified=False)))


WRAPPERS_SHA = '2f16f6dcba47123590e6156dccd4670b85132bae6f120fa57211b38f29d2ab5a'
if __name__ == '__main__':
    main()
