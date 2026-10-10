# SPDX-License-Identifier: MIT
"""Build-only unchanged original raw LSE artifacts; never a runtime provider.

Run only inside the admitted, leased GPU/SDK qualification window. Uses the
installed reference Torch/Triton stack, compiles through JITFunction.warmup,
and launches no kernel or model. Saves original IR/PTX/cubin and C17 descriptor.
No source rewrite, dependency install, tokenizer, model download/hash/conversion.
"""
import argparse
import datetime
import hashlib
import importlib.util
import inspect
import json
import re
import sys
from pathlib import Path

PIN = '17c73e189f5e6a5304cda7ea37f086f9c49b4788'
TORCH_PIN = '9186a08b2c12b534aa935ca92e3f94834939c06a'
SOURCE_SHA256 = 'bc1681e7c53a6a322cb3b12ff0c3a208b17456662d84a822279de49e84ee3d42'


def digest(data):
    return hashlib.sha256(data).hexdigest()


def parameters(ptx, symbol):
    match = re.search(r'\.entry\s+' + re.escape(symbol) + r'\s*\((.*?)\)', ptx, re.S)
    if not match:
        raise ValueError('Original kernel PTX entry signature is missing')
    params = [p.strip() for p in match.group(1).split(',') if p.strip()]
    for param in params:
        if not re.fullmatch(r'\.param\s+\.(?:u64|b64)\s+[\w.$]+', param):
            raise ValueError('Unqualified original raw-LSE parameter ABI: ' + param)
    if not 2 <= len(params) <= 4:
        raise ValueError('Original raw LSE needs two tensors and at most two zero scratch pointers')
    return params


def metadata_of(kernel):
    metadata = kernel.metadata
    if hasattr(metadata, '_asdict'):
        return metadata._asdict()
    if isinstance(metadata, dict):
        return dict(metadata)
    return vars(metadata)


def save_kernel(output, name, kernel):
    metadata = metadata_of(kernel)
    if metadata['num_warps'] != 4 or metadata.get('num_ctas', 1) != 1:
        raise ValueError('Original raw LSE requires four warps and one CTA')
    if tuple(metadata.get('cluster_dims', (1, 1, 1))) != (1, 1, 1):
        raise ValueError('Unqualified raw-LSE cluster launch')
    for key in ('global_scratch_size', 'profile_scratch_size', 'gsan_enabled',
                'launch_cooperative_grid', 'launch_pdl'):
        if metadata.get(key, 0):
            raise ValueError('Unqualified nonzero raw-LSE compiler option: ' + key)
    symbol = metadata['name']
    if not re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.$]*', symbol) or len(symbol.encode()) >= 128:
        raise ValueError('Unqualified original raw-LSE entry name')
    ptx = kernel.asm['ptx']
    signature = parameters(ptx, symbol)
    binary = bytes(kernel.asm['cubin'])
    if not binary.startswith(b'\x7fELF') or not 64 <= len(binary) <= 16777216:
        raise ValueError('Invalid original raw-LSE CUDA binary')
    shared = int(metadata['shared'])
    if not 0 <= shared <= 2147483647:
        raise ValueError('Original raw-LSE dynamic shared extent is invalid')
    artifacts = {}
    for kind in ('ttir', 'ttgir', 'llir', 'ptx', 'cubin'):
        if kind not in kernel.asm:
            continue
        data = binary if kind == 'cubin' else str(kernel.asm[kind]).encode()
        path = output / (name + '.' + kind)
        path.write_bytes(data)
        artifacts[path.name] = {'bytes': len(data), 'sha256': digest(data)}
    return {'symbol': symbol, 'arguments': len(signature), 'ptx_parameters': signature,
            'warps': 4, 'ctas': 1, 'shared_bytes': shared,
            'metadata': metadata, 'artifacts': artifacts}, binary


def array(name, data):
    lines = ['static const unsigned char ' + name + '[] __attribute__((aligned(16))) = {']
    for start in range(0, len(data), 24):
        lines.append('    ' + ','.join(str(v) for v in data[start:start + 24]) + ',')
    return '\n'.join(lines + ['};'])


def build(args):
    root = args.source.resolve()
    output = args.output.resolve()
    if not output.is_relative_to(root) or output == root:
        raise ValueError('Build artifacts must remain in a persistent source-worktree subdirectory')
    if output.exists():
        raise ValueError('Original raw-LSE output directory already exists')
    if not 1 <= args.vocabulary <= 1073741823:
        raise ValueError('Invalid original raw-LSE vocabulary')
    stride = args.stride or args.vocabulary
    if not args.vocabulary <= stride <= 4294967295:
        raise ValueError('Invalid original raw-LSE stride')
    source = root / 'third_party/tensorfold-v061-path/src/tensorfold/cuda/logprobs.py'
    original = source.read_bytes()
    if digest(original) != SOURCE_SHA256:
        raise ValueError('Frozen original raw-logprob source changed')
    # Imports can initialize the CUDA SDK; the invoking supervisor must already
    # hold the coordinated ownership/lease. No acquisition is implied here.
    import torch
    import triton
    from triton.runtime import driver
    if str(torch.version.git_version) != TORCH_PIN:
        raise ValueError('Torch source pin differs from the qualified reference')
    if str(triton.__version__) != args.expect_triton:
        raise ValueError('Triton version differs from the invoking reference stack')
    target = driver.active.get_current_target()
    if target.backend != 'cuda' or int(target.warp_size) != 32:
        raise ValueError('Original raw-LSE artifact requires the reference NVIDIA target')
    spec = importlib.util.spec_from_file_location('lie_original_logprobs_build_only', source)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    tiles = (args.vocabulary + 1023) // 1024
    finish_block = 1 << (tiles - 1).bit_length()
    output.mkdir()
    (output / 'original-logprobs.py').write_bytes(original)
    # warmup compiles with MockTensor pointer types. Their optimistic16-byte
    # specialization is explicitly enforced by the C launch contract.
    parts = module._parts.warmup(torch.bfloat16, torch.float32, stride,
                                args.vocabulary, tiles, 1024,
                                grid=(1, tiles), num_warps=4)
    finish = module._finish.warmup(torch.float32, torch.float32, tiles,
                                  finish_block, grid=(1,), num_warps=4)
    first, first_binary = save_kernel(output, 'parts', parts)
    last, last_binary = save_kernel(output, 'finish', finish)
    code = ['/* SPDX-License-Identifier: MIT */',
            '/* Unchanged TensorFold' + PIN + ' raw LSE, build-only compiled artifacts.',
            ' * Original MIT notice: third_party/TensorFold-LICENSE. */',
            '#include "lie/cuda_logprob_lse.h"', array('parts_binary', first_binary),
            array('finish_binary', last_binary),
            'static const lie_cuda_logprob_lse_bundle bundle = {',
            '    .abi_version=1,.struct_bytes=sizeof(lie_cuda_logprob_lse_bundle),',
            '    .columns=' + str(args.vocabulary) + ',.stride=' + str(stride) + ',.sm=' + str(target.arch) + ',',
            '    .source_sha256="' + SOURCE_SHA256 + '",']
    for field, record in (('parts', first), ('finish', last)):
        code.append('    .' + field + '={.data=' + field + '_binary,.bytes=sizeof(' + field + '_binary),')
        code.append('        .symbol="' + record['symbol'] + '",.warps=4,.ctas=1,.shared_bytes=' +
                    str(record['shared_bytes']) + ',.arguments=' + str(record['arguments']) + '},')
    code += ['};', 'const lie_cuda_logprob_lse_bundle *lie_cuda_logprob_lse_generated(void) {return &bundle;}']
    generated = '\n'.join(code) + '\n'
    (output / 'original-logprob-lse.c').write_text(generated)
    compiler_sources = {}
    for name in ('triton.runtime.jit', 'triton.compiler.compiler', 'triton.backends.nvidia.driver'):
        try:
            imported = importlib.import_module(name)
            path = Path(inspect.getfile(imported))
            compiler_sources[name] = {'path': str(path), 'sha256': digest(path.read_bytes())}
        except (ImportError, TypeError, OSError) as error:
            compiler_sources[name] = {'inspection_error': str(error)}
    manifest = {'schema': 1, 'created_utc': datetime.datetime.now(datetime.timezone.utc).isoformat(),
                'original_pin': PIN, 'source_sha256': SOURCE_SHA256,
                'torch': str(torch.__version__), 'torch_git': str(torch.version.git_version),
                'triton': str(triton.__version__), 'cuda': str(torch.version.cuda),
                'target': {'backend': target.backend, 'arch': target.arch, 'warp_size': target.warp_size},
                'vocabulary': args.vocabulary, 'stride': stride, 'tiles': tiles,
                'finish_block': finish_block, 'original_width': max(1, 134217728 // (48 * args.vocabulary)),
                'parts': first, 'finish': last, 'compiler_source_identity': compiler_sources,
                'generated_c_sha256': digest(generated.encode()),
                'compiled_original_only': True, 'kernels_launched': False, 'model_run': False,
                'device_numerical_accepted': False, 'performance_accepted': False,
                'production_runtime': 'C17+CUDA-driver; generated immutable original numerical artifacts'}
    (output / 'manifest.json').write_text(json.dumps(manifest, indent=2, default=str) + '\n')
    print(json.dumps({'manifest': str(output / 'manifest.json'),
                      'generated_c': str(output / 'original-logprob-lse.c'),
                      'kernels_launched': False, 'device_numerical_accepted': False}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--vocabulary', type=int, required=True)
    parser.add_argument('--stride', type=int, default=0)
    parser.add_argument('--expect-triton', required=True)
    build(parser.parse_args())


if __name__ == '__main__':
    main()
