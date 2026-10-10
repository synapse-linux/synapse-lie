# SPDX-License-Identifier: MIT
"""Materialize original vector gather/eligibility/memory definitions, source only."""
import hashlib
import importlib.util
import json
from pathlib import Path


def generate(root):
    spec = importlib.util.spec_from_file_location('original_definitions', root / 'tools/tensorfold-v061/extract-pytorch-topk.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    records = []

    def source(capsule, path):
        directory = root / 'third_party' / capsule
        inventory = json.loads((directory / 'source.json').read_text())
        assert inventory['commit'] == original.PIN
        data = (directory / path).read_bytes()
        assert hashlib.sha256(data).hexdigest() == inventory['files'][path]['sha256']
        return data.decode()

    def take(capsule, path, needle, guard=False, end=None):
        text = source(capsule, path)
        if end:
            at = text.index(needle)
            body = text[at:text.index(end, at)]
        else:
            body = original.definition(text, needle)
        result = body
        if guard:
            start = result.index('(', result.index('__global__'))
            result = result[:start + 1] + 'const uint32_t *lie_guard, ' + result[start + 1:]
            opened = result.index('{', start)
            result = result[:opened + 1] + '\n    if (*lie_guard) return;\n' + result[opened + 1:]
        records.append({'capsule': capsule, 'path': path, 'needle': needle,
                        'kernel_guard_added': guard, 'original_sha256': hashlib.sha256(body.encode()).hexdigest(),
                        'materialized_sha256': hashlib.sha256(result.encode()).hexdigest()})
        return result + '\n'

    header = '''/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original PyTorch9186a08b2c vector gather, eligibility and memory methods.
 * BSD3 notices: third_party/pytorch-9186a08b2c-{candidates,index-gather}/LICENSE.
 * Uniform immutable guard only; no ATen/Python/CPU model runtime. */
#ifndef LIE_CUDA_LOGPROB_GATHER_PINNED_CUH
#define LIE_CUDA_LOGPROB_GATHER_PINNED_CUH
#include "gather_pinned.cuh"
#define CUDA_KERNEL_ASSERT_VERBOSE(cond,...) \\
    if(__builtin_expect(!static_cast<bool>(cond),0)) \\
        __assert_fail(#cond,__FILE__,static_cast<unsigned int>(__LINE__),__func__)
namespace lie_logprob_gather_pinned {
// Private original eligibility facade only. C17 owns iterator metadata.
struct TensorIterator {
    const lie_cuda_gather_sizes *s;
    int ndim() const {return (int)s->dimensions;}
    const int64_t *strides(int n) const {return s->strides[n];}
    const int64_t *shape() const {return s->shape;}
    int64_t element_size(int n) const {return n==2?8:2;}
};
namespace at {namespace native {namespace memory {
'''
    memory = 'aten/src/ATen/native/cuda/MemoryAccess.cuh'
    capsule = 'pytorch-9186a08b2c-candidates'
    for needle in ('template <typename T>\n__inline__ size_t get_alignment',
                   'template <>\n__inline__ size_t get_alignment<size_t>'):
        header += take(capsule, memory, needle)
    header += take(capsule, memory, 'template <bool Value, class... Args>', end='template <int Size>\nunion Vec;')
    header += 'template <int Size> union Vec;\n'
    for needle in ('template <>\nunion Vec<4>', 'template <>\nunion Vec<8>',
                   'template <>\nunion alignas(16) Vec<16>',
                   'template <int Alignment, typename T>\n__device__ __inline__ Vec<Alignment> ld_vec',
                   'template <int Alignment, typename T>\n__device__ __inline__ void st_vec'):
        header += take(capsule, memory, needle)
    header += '}\n'
    header += take(capsule, 'aten/src/ATen/native/cuda/IndexKernelUtils.h', 'template<int alignment>\ninline bool fast_gather_kernel_eligible')
    header += take('pytorch-9186a08b2c-index-gather', 'aten/src/ATen/native/cuda/IndexKernelUtils.cu',
                   'template <int Alignment, typename index_t>\n__global__ void vectorized_gather_kernel', guard=True)
    header += '}}\n}\n#undef CUDA_KERNEL_ASSERT_VERBOSE\n#endif\n'
    launcher = original.definition(source('pytorch-9186a08b2c-index-gather', 'aten/src/ATen/native/cuda/IndexKernelUtils.cu'),
                                   'template <int64_t Alignment, typename index_t>\nvoid vectorized_gather_kernel_launch')
    return header, {'schema': 1, 'upstream_commit': original.PIN, 'definitions': records,
                    'header_sha256': hashlib.sha256(header.encode()).hexdigest(),
                    'original_launch_source_sha256': hashlib.sha256(launcher.encode()).hexdigest(),
                    'scope': 'Original first-dimension vectorized16 gather; C17 owns exact original launch geometry',
                    'compiled': False, 'tested': False, 'gpu_numerical_accepted': False}


if __name__ == '__main__':
    root = Path(__file__).resolve().parents[2]
    header, metadata = generate(root)
    (root / 'kernels/cuda/logprob_gather_pinned.cuh').write_text(header)
    (root / 'kernels/cuda/logprob_gather_pinned.json').write_text(json.dumps(metadata, indent=2) + '\n')
    print('Materialized original vector gather definitions:', len(metadata['definitions']), '(SOURCE ONLY)')
