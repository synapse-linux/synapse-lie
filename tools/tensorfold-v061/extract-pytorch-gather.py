#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Preserve the recorded original I64 scatter/gather kernel and byte offsets.

The original device lambda and numerical definitions are unchanged. The launch
kernel gains only a uniform immutable guard. C17 owns TensorIterator metadata;
there is no Torch/ATen production runtime. --check is source-only validation.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path


def generate(root):
    spec = importlib.util.spec_from_file_location('original_definitions', root / 'tools/tensorfold-v061/extract-pytorch-topk.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    reference = root / 'third_party/pytorch-9186a08b2c-candidates'
    inventory = json.loads((reference / 'source.json').read_text())
    assert inventory['commit'] == original.PIN
    records = []

    def take(path, needle, guard=False, nvidia=False):
        full = 'aten/src/ATen/' + path
        payload = (reference / full).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == inventory['files'][full]['sha256']
        text = payload.decode()
        if nvidia:
            text = text[text.index('#else'):]
        body = original.definition(text, needle)
        result = body
        if guard:
            start = result.index('(', result.index('__global__'))
            result = result[:start + 1] + 'const uint32_t *lie_guard, ' + result[start + 1:]
            opened = result.index('{', start)
            result = result[:opened + 1] + '\n  if (*lie_guard) return;\n' + result[opened + 1:]
        records.append({'path': full, 'needle': needle, 'nvidia_section': nvidia,
                        'kernel_guard_added': guard,
                        'original_sha256': hashlib.sha256(body.encode()).hexdigest(),
                        'materialized_sha256': hashlib.sha256(result.encode()).hexdigest()})
        return result + '\n'

    header = '''/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Generated from PyTorch9186a08b2c. Original BSD3 notice:
 * third_party/pytorch-9186a08b2c-candidates/LICENSE.
 * Original I64 gather arithmetic unchanged; uniform kernel guard only.
 * NO Torch/ATen runtime. */
#ifndef LIE_CUDA_GATHER_PINNED_CUH
#define LIE_CUDA_GATHER_PINNED_CUH
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <type_traits>
#ifdef USE_ROCM
#error This gather preserves the recorded NVIDIA path
#endif
#define C10_WARP_SIZE 32
#define C10_HOST_DEVICE __host__ __device__
#define C10_DEVICE __device__
#define C10_LAUNCH_BOUNDS_2(nt,vt) __launch_bounds__(nt,vt)
#define TORCH_CHECK(cond,...) assert(cond)
#if defined(NDEBUG)
extern "C" {
#if defined(__CUDA_ARCH__) && !(defined(__clang__) && defined(__CUDA__))
__host__ __device__
#endif
void __assert_fail(const char *,const char *,unsigned int,const char *) noexcept __attribute__((__noreturn__));
}
#endif
#define CUDA_KERNEL_ASSERT(cond) \\
  if(__builtin_expect(!static_cast<bool>(cond),0)) { \\
    __assert_fail(#cond,__FILE__,static_cast<unsigned int>(__LINE__),__func__); \\
  }
// Original default NVIDIA nonverbose assertion preserves its full predicate.
#define CUDA_KERNEL_ASSERT_VERBOSE(cond,...) CUDA_KERNEL_ASSERT(cond)
namespace lie_gather_pinned {
namespace at {namespace cuda {namespace detail {
'''
    for needle in ('template <typename Value>\nstruct DivMod',
                   'template <typename Value>\nstruct IntDivider',
                   'template <>\nstruct IntDivider<unsigned int>'):
        header += take('cuda/detail/IntegerDivider.cuh', needle)
    header += '}}}\nconstexpr int MAX_DIMS=25;\n'
    header += take('cuda/detail/OffsetCalculator.cuh', 'template <int NARGS, typename index_t = uint32_t, bool signed_strides = false>')
    header += take('native/cuda/thread_constants.h', 'constexpr uint32_t num_threads()', nvidia=True)
    header += take('native/cuda/thread_constants.h', 'constexpr int thread_work_size()', nvidia=True)
    for needle in ('class TensorAssign {', 'template <int N> struct alignas(N) OpaqueType',
                   'template <int nt, int vt, typename func_t>\nC10_LAUNCH_BOUNDS_2(nt, vt)'):
        header += take('native/cuda/ScatterGatherKernel.cu', needle, guard='C10_LAUNCH_BOUNDS' in needle)
    header += '''template<int scalar_bytes>
static cudaError_t launch_original_indexed(const lie_cuda_gather_args *a,const lie_cuda_gather_sizes *z,
                                         int64_t index_size,int64_t index_stride) {
    const int64_t *strides[]={z->strides[0],z->strides[1],z->strides[2]};
    OffsetCalculator<3> offset_calc((int)z->dimensions,z->shape,strides);
    char *self_ptr=(char *)a->output.data,*src_ptr=(char *)a->input.data,*index_ptr=(char *)a->indices.data;
    int64_t numel=(int64_t)z->elements;
    constexpr bool is_scatter_like=false;
    using scalar_t=OpaqueType<scalar_bytes>;
    using index_t=int64_t;
    const TensorAssign f;
'''
    header += take('native/cuda/ScatterGatherKernel.cu', 'auto loop = [=]C10_DEVICE(int i)')
    header += '''    _scatter_gather_elementwise_kernel<num_threads(),thread_work_size()>
        <<<z->grid_x,z->block_threads,0,(cudaStream_t)a->stream>>>(
            (const uint32_t *)a->guard.data,(int)z->elements,loop);
    return cudaGetLastError();
}
template<int scalar_bytes>
static cudaError_t launch_original(const lie_cuda_gather_args *a,const lie_cuda_gather_sizes *z) {
    return launch_original_indexed<scalar_bytes>(a,z,z->source_columns,1);
}
}
#undef CUDA_KERNEL_ASSERT_VERBOSE
#undef CUDA_KERNEL_ASSERT
#undef TORCH_CHECK
#undef C10_LAUNCH_BOUNDS_2
#undef C10_DEVICE
#undef C10_HOST_DEVICE
#undef C10_WARP_SIZE
#endif
'''
    #128*8 lies below every recorded NVIDIA SM limit; the original two-argument
    #launch-bounds macro resolves to exactly(128,8) for the admitted SM121 port.
    assert len(records) == 10
    return header, {'schema': 1, 'upstream_commit': original.PIN, 'definitions': records,
                    'header_sha256': hashlib.sha256(header.encode()).hexdigest(),
                    'launch_bounds': [128, 8], 'scope': 'NVIDIA contiguous last-dimension I64/BF16 gather',
                    'cuda_compiled': False, 'gpu_arithmetic_tested': False,
                    'main_sampler_selected': False, 'whole_algorithm_parity': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    source, report = generate(root)
    target, metadata = root / 'kernels/cuda/gather_pinned.cuh', root / 'kernels/cuda/gather_pinned.json'
    encoded = json.dumps(report, sort_keys=True, indent=2) + '\n'
    if args.check:
        assert target.read_text() == source and metadata.read_text() == encoded
    else:
        target.write_text(source)
        metadata.write_text(encoded)
    print('Original gather definitions:', len(report['definitions']), '(SOURCE ONLY; NO CUDA ARITHMETIC)')


if __name__ == '__main__':
    main()
