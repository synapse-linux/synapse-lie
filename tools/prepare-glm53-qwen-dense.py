#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Select Qwen's dense Q8 numerical paths; no model, build or GPU access."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ORIGIN = 'src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp'
PIN_SHA = 'c814538cb15699f3c0ace8d4abc4773efc6d9bbf78c0e2a663fc4554f0d0b331'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def cut(text, start, after):
    if text.count(start) != 1 or text.count(after) != 1:
        raise ValueError('Original numerical extraction markers differ')
    return text[text.index(start):text.index(after)]


def end_brace(text, start):
    depth = 0
    for i in range(start, len(text)):
        if text[i] == '{':
            depth += 1
        elif text[i] == '}':
            depth -= 1
            if depth == 0:
                return i + 1
    raise ValueError('Unbalanced retained numerical source')


def discard_false_branch(text, marker):
    if text.count(marker) != 1:
        raise ValueError('Inactive specialization branch differs')
    start = text.index(marker)
    end = end_brace(text, text.index('{', start))
    tail = end
    while text[tail].isspace():
        tail += 1
    replacement = ''
    if text.startswith('else {', tail):
        finish = end_brace(text, text.index('{', tail))
        replacement = text[text.index('{', tail):finish]
        end = finish
    return text[:start] + replacement + text[end:]


def specialize(raw):
    """Keep the exact all-false dense-Q8 specialization, without other models."""
    text = raw.decode()
    for marker in ['if constexpr (kAttention) {', 'if constexpr (kHcMix) {',
                   'if constexpr (kSsmConv) {']:
        text = discard_false_branch(text, marker)
    first = text.index('template<int BM')
    after = text.index('  static_assert(WM * WN == 8,', first)
    header = '''template<int BM, int BN, int BK, int WM, int WN, int kRowGroup = 1>
__launch_bounds__(256) __global__ void DenseF16GEMMKernel(
    const void* __restrict__ w, const __half* __restrict__ x,
    float* __restrict__ y, std::size_t batch, std::size_t m, std::size_t k) {
  constexpr bool kHalfWeights = false, kHcUpChains = false, kHcMix = false;
'''
    text = text[:first] + header + text[after:]
    text = text.replace('kSsmConv ? kSsmProjectionTileTokens : 16', '16')
    if any(name in text for name in ['AttentionProjectionOutput', 'attention.',
                                     'conv_w', 'mixed_q8', 'kSsmConv']):
        raise ValueError('Non-dense model dependency survived selection')
    banner = '''// SPDX-License-Identifier: MIT
// Dense Q8 specialization selected from owned LIE-Q2, not a new equation.
// Only inactive attention/SSM/mHC epilogues and optional arguments are removed.
// The Q8 loader, F16 WMMA accumulation and output stores are retained verbatim.
// See config/glm53-qwen-dense-port.json and tools/prepare-glm53-qwen-dense.py.
'''
    return (banner + text.rstrip() + '\n').encode()


def select(base):
    raw = (base / ORIGIN).read_bytes()
    if digest(raw) != PIN_SHA:
        raise ValueError('Owned Qwen numerical snapshot differs')
    text = raw.decode()
    start = text.index('__device__ __forceinline__ void CodesToHalves(')
    half_fn = text[start:end_brace(text, text.index('{', start))] + '\n'
    magic = next(line for line in text.splitlines(True) if line.startswith('constexpr std::uint32_t kHalfMagic ='))
    return {
        'layout.inc': cut(text, "/// The W8A8 GEMM's activation tiles:",
                          '/// One token per block keeps independent rows in flight.').encode(),
        'w8a8.inc': cut(text, 'struct Q8_0Block {', '// Routed expert GEMMs:').encode(),
        'f16-fragments.inc': cut(text, '// F16 WMMA fragments (wave32):',
                                 '// Keep indexer queries in F32:').encode(),
        'q8-halves.inc': (magic + half_fn).encode(),
        'f16-original.inc': cut(text, '/// Dense F16 WMMA GEMM over Q8_0 or F16 weights:',
                                'bool AttentionF16Gemm(').encode(),
        'LICENSE': (base / 'LICENSE').read_bytes(),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('source', nargs='?', type=Path)
    parser.add_argument('--verify', action='store_true')
    args = parser.parse_args()
    receipt = json.loads((ROOT / 'config/glm53-qwen-dense-port.json').read_text())
    dest = ROOT / receipt['destination']
    if args.verify:
        selected = {name: (dest / name).read_bytes() for name in receipt['files']}
    else:
        if args.source is None:
            parser.error('source is required without --verify')
        base = args.source.resolve()
        if not base.is_relative_to(ROOT.parents[1]):
            raise ValueError('Source must be inside independently fetched owned LIE')
        if dest.exists():
            raise FileExistsError('Preserve existing sources; use --verify')
        selected = select(base)
    for name, checksum in receipt['files'].items():
        if digest(selected[name]) != checksum:
            raise ValueError(f'Selected numerical bytes differ: {name}')
    body = specialize(selected['f16-original.inc'])
    if digest(body) != receipt['adapted_body_sha256'] or body != (ROOT / receipt['adapted_body']).read_bytes():
        raise ValueError('Owned dense specialization differs')
    if not args.verify:
        dest.mkdir(parents=True)
        for name, data in selected.items():
            with (dest / name).open('xb') as out:
                out.write(data)
    print(json.dumps({'selected_files_verified': len(selected), 'numerical_specialization_reproduced': True,
                      'GPU_access': False, 'model_access': False}))


if __name__ == '__main__':
    main()
