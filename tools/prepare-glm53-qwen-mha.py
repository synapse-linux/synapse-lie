#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Select owned Qwen WMMA numerics for Flash dense attention; no GPU access."""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('dense_port', ROOT / 'tools/prepare-glm53-qwen-dense.py')
dense = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dense)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def selected(base):
    files = dense.select(base)  # checks the complete owned source SHA256
    text = (base / dense.ORIGIN).read_text()
    attention = dense.cut(text, 'constexpr std::uint32_t kWmmaHeadDim =',
                          '// W8A8 int8 WMMA GEMM over the GGUF Q8_0 weights,')
    raw = attention.encode()
    start = text.index('__device__ __forceinline__ v16h LoadFrag(')
    frag = text[start:dense.end_brace(text, text.index('{', start))] + '\n'
    for before, after in [
        ('kWmmaQueryHeads = 24;', 'kWmmaQueryHeads = 64;'),
        ('kWmmaKvHeads = 2;', 'kWmmaKvHeads = 64;'),
        ('kWmmaHeads = 2;', 'kWmmaHeads = 1;'),
        ('kWmmaQueryRows = 16;', 'kWmmaQueryRows = 32;'),
        ('WmmaCausalAttentionKernel(', 'FlashDenseAttentionKernel('),
    ]:
        if attention.count(before) != 1:
            raise ValueError('Qwen attention selection differs: ' + before)
        attention = attention.replace(before, after)
    banner = '// SPDX-License-Identifier: MIT\n// Selected owned LIE/Qwen WMMA; Flash 64 independent heads, 32 queries per CTA.\n// Only the dense specialization is instantiated; no output gate or block mask.\n// See config/glm53-qwen-mha-port.json and tools/prepare-glm53-qwen-mha.py.\n'
    attention = banner + attention.rstrip() + '\n'
    projection = dense.specialize(files['f16-original.inc']).decode()
    projection = projection[projection.index('/// Dense F16 WMMA GEMM'):]
    projection = projection.replace('DenseF16GEMMKernel(', 'MhaProjectionKernel(')
    projection = projection.replace('kHalfWeights = false,', 'kHalfWeights = true,')
    projection = '// SPDX-License-Identifier: MIT\n// Original Qwen half-weight specialization; only inactive model epilogues removed.\n// Temporary halves derive from original Q8 weights; no stored model conversion.\n' + projection
    projection = '\n'.join(line.rstrip() for line in projection.splitlines()) + '\n'
    return {
        'attention-original.inc': raw,
        'f16-original.inc': files['f16-original.inc'],
        'f16-fragments.inc': files['f16-fragments.inc'],
        'f16-load.inc': frag.encode(),
        'q8-halves.inc': files['q8-halves.inc'],
        'LICENSE': files['LICENSE'],
    }, {'qwen_mha_attention.hip.inc': attention.encode(),
        'qwen_mha_projection.hip.inc': projection.encode()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('source', type=Path)
    p.add_argument('--verify', action='store_true')
    p.add_argument('--refresh', action='store_true')
    args = p.parse_args()
    files, bodies = selected(args.source)
    dest = ROOT / '.deps/glm53-qwen-mha-kernels-v1'
    meta = ROOT / 'config/glm53-qwen-mha-port.json'
    manifest = {
        'schema': 'synapse-lie.glm53-qwen-mha-port.v1',
        'source_snapshot_kind': 'Owned retained LIE-Q2, not pristine upstream',
        'owned_source': 'LIE-Q2 kernels.hip.cpp c814538cb15699f3c0ace8d4abc4773efc6d9bbf78c0e2a663fc4554f0d0b331',
        'upstream': 'https://github.com/gufo-org/gufo',
        'upstream_pin': 'f783fedb9bea2ec7de941f6da4e02f4a4596b29e',
        'kernel_source': dense.ORIGIN, 'kernel_source_sha256': dense.PIN_SHA,
        'destination': str(dest.relative_to(ROOT)),
        'files': {n: sha(b) for n, b in files.items()},
        'adapted': {n: sha(b) for n, b in bodies.items()},
        'stored_weight_conversion': False,
        'adaptations': ['64 distinct expanded KV/query heads; dense32x16 tile',
                        'Original half-weight GEMM specialization for temporary Q8 expansion',
                        'No RoPE, attention output gate or sparse mask in this entry'],
        'GPU_qualified': False, 'model_quality_qualified': False,
        'performance_qualified': False,
    }
    if args.verify:
        assert json.loads(meta.read_text()) == manifest
        for n, b in files.items():
            assert (dest / n).read_bytes() == b, n
        for n, b in bodies.items():
            assert (ROOT / 'src/models/glm53' / n).read_bytes() == b, n
    else:
        if args.refresh:
            old = json.loads(meta.read_text())
            for n, h in old['files'].items():
                assert sha((dest / n).read_bytes()) == h, n
            for n, h in old['adapted'].items():
                assert sha((ROOT / 'src/models/glm53' / n).read_bytes()) == h, n
        dest.mkdir(parents=True, exist_ok=args.refresh)
        for n, b in files.items():
            (dest / n).write_bytes(b)
        for n, b in bodies.items():
            with (ROOT / 'src/models/glm53' / n).open('wb' if args.refresh else 'xb') as f:
                f.write(b)
        with meta.open('w' if args.refresh else 'x') as f:
            f.write(json.dumps(manifest, indent=2) + '\n')
    print(json.dumps({'verified': args.verify, 'selected_files': len(files),
                      'adapted_bodies': len(bodies), 'GPU_access': False}))


if __name__ == '__main__':
    main()
