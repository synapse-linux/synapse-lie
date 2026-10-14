#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Materialize original small/large sort numerical bodies, without ATen.

The small original kernels also remain unguarded in an occupancy-only namespace
so admission queries the original function, rather than a guard-modified kernel.
--check verifies source regeneration only; no CUDA or numerical execution.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re


def generate(root):
    path = root / 'tools/tensorfold-v061/extract-pytorch-topk.py'
    spec = importlib.util.spec_from_file_location('original_definitions', path)
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    reference = root / 'third_party/pytorch-9186a08b2c-candidates'
    inventory = json.loads((reference / 'source.json').read_text())
    assert inventory['commit'] == original.PIN
    records = []

    def take(path, needle, guard=False, purpose='execution'):
        full = 'aten/src/ATen/' + path
        payload = (reference / full).read_bytes()
        assert hashlib.sha256(payload).hexdigest() == inventory['files'][full]['sha256']
        body = original.definition(payload.decode(), needle)
        result = body
        if guard:
            function = re.search(r'__global__\s+void\s+', result).start()
            opened = result.index('(', function)
            separator = '' if result[opened + 1:opened + 2] == '\n' else ' '
            result = result[:opened + 1] + 'const uint32_t *lie_guard,' + separator + result[opened + 1:]
            start = result.index('{', opened)
            result = result[:start + 1] + '\n  if (*lie_guard) return;\n' + result[start + 1:]
        records.append({'path': full, 'needle': needle, 'purpose': purpose,
                        'kernel_guard_added': guard,
                        'original_sha256': hashlib.sha256(body.encode()).hexdigest(),
                        'materialized_sha256': hashlib.sha256(result.encode()).hexdigest()})
        return result + '\n'

    header = '''/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Generated from recorded PyTorch9186a08b2c original sort definitions.
 * Original BSD3 notice: third_party/pytorch-9186a08b2c-candidates/LICENSE.
 * NO Torch/ATen runtime. Numerical bodies unchanged; uniform guards only. */
#ifndef LIE_CUDA_SORT_PINNED_CUH
#define LIE_CUDA_SORT_PINNED_CUH
#include "topk_pinned.cuh"
#include <cmath>
#define C10_HOST_DEVICE __host__ __device__
#define C10_LAUNCH_BOUNDS_1(n) __launch_bounds__(n)
#define ROCM_HIPCUB(x) x
#define C10_UNLIKELY(expr) (__builtin_expect(static_cast<bool>(expr),0))
#define CUDA_KERNEL_ASSERT(cond) \\
  if(C10_UNLIKELY(!(cond))) { \\
    __assert_fail(#cond,__FILE__,static_cast<unsigned int>(__LINE__),__func__); \\
  }
#define CUDA_KERNEL_LOOP_TYPE(i,n,index_type) \\
  int64_t _i_n_d_e_x=((int64_t)blockIdx.x)*blockDim.x+threadIdx.x; \\
  for(index_type i=_i_n_d_e_x;_i_n_d_e_x<(n);_i_n_d_e_x+=blockDim.x*gridDim.x,i=_i_n_d_e_x)
#define CUDA_KERNEL_LOOP(i,n) CUDA_KERNEL_LOOP_TYPE(i,n,int)
namespace lie_sort_pinned {
namespace at_cuda_detail {namespace cub=::cub;}
'''
    header += take('cuda/DeviceUtils.cuh', '__device__ __forceinline__ void WARP_SYNC(')
    header += 'namespace at {\n'
    header += take('NumericUtils.h', 'template <typename T, std::enable_if_t<std::is_floating_point_v<T>, int> = 0>')
    header += '''namespace cuda {namespace detail {
template<class T,class I> using TensorInfo=lie_topk_pinned::at::cuda::detail::TensorInfo<T,I>;
template<class T,class I,int D> using IndexToOffset=lie_topk_pinned::at::cuda::detail::IndexToOffset<T,I,D>;
constexpr int CUDA_NUM_THREADS=1024;
'''
    for needle in ('template <typename Value>\nstruct DivMod',
                   'template <typename Value>\nstruct IntDivider',
                   'template <>\nstruct IntDivider<unsigned int>'):
        header += take('cuda/detail/IntegerDivider.cuh', needle)
    header += '}namespace cub {namespace detail {\n'
    header += 'template<class T> using cuda_type=lie_topk_pinned::at::cuda::cub::detail::cuda_type<T>;\n'
    for needle in ('template <int N> struct alignas(N) OpaqueType',
                   'template <> struct alignas(8) OpaqueType<8>'):
        header += take('cuda/cub.h', needle)
    header += '}}}namespace native {\n'
    header += '''using lie_topk_pinned::at::native::getLinearBlockId;
template<class T,class I> using StridedRandomAccessor=lie_topk_pinned::at::native::StridedRandomAccessor<T,I>;
'''
    for needle in ('template <typename scalar_t, bool handleNaN = false>\nstruct GTOp',
                   'template <typename scalar_t, bool handleNaN = false>\nstruct LTOp'):
        header += take('native/cuda/SortingCommon.cuh', needle)
    for needle in ('template <typename T>\n__device__ inline void swapVars(',
                   'template <typename Comparator, typename K, typename V>\n__device__ inline void bitonicSwap(',
                   'template <int Power2SortSize, typename IndexType, typename Comparator,'):
        header += take('native/cuda/SortUtils.cuh', needle)
    small = ('template <int KeyDims, int ValueDims, int block_dim_x, int max_block_dim_y,',
             'template <int KeyDims, int ValueDims, int sort_size, int max_block_dim_y,')
    for needle in small:
        header += take('native/cuda/SortUtils.cuh', needle, True)
    header += 'namespace occupancy {\n'
    for needle in small:
        header += take('native/cuda/SortUtils.cuh', needle, False, 'original occupancy query only')
    header += '}\n'
    header += take('native/cuda/SortUtils.cuh', 'template <int KeyDims, int ValueDims,\n          int block_size, int items_per_thread,', True)
    header += take('native/cuda/SortStable.cu', 'struct offset_t {')
    for needle in ('template <typename scalar_t>\n__global__ void sort_postprocess_kernel(',
                   'C10_LAUNCH_BOUNDS_1(at::cuda::detail::CUDA_NUM_THREADS)\n__global__ void fill_index_and_segment_kernel(',
                   'C10_LAUNCH_BOUNDS_1(at::cuda::detail::CUDA_NUM_THREADS)\n__global__ void fill_reverse_indices_kernel('):
        header += take('native/cuda/SortStable.cu', needle, True)
    header += '''}}}
#undef CUDA_KERNEL_LOOP
#undef CUDA_KERNEL_LOOP_TYPE
#undef CUDA_KERNEL_ASSERT
#undef C10_UNLIKELY
#undef ROCM_HIPCUB
#undef C10_LAUNCH_BOUNDS_1
#undef C10_HOST_DEVICE
#endif
'''
    assert not any(forbidden in header for forbidden in ('TensorBase', 'CUDACachingAllocator', 'getCurrentCUDAStream', 'DeviceArray'))
    return header, {'schema': 1, 'upstream_commit': original.PIN, 'definitions': records,
                    'header_sha256': hashlib.sha256(header.encode()).hexdigest(),
                    'cuda_compiled': False, 'gpu_arithmetic_tested': False,
                    'whole_algorithm_parity': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    source, report = generate(root)
    target, metadata = root / 'kernels/cuda/sort_pinned.cuh', root / 'kernels/cuda/sort_pinned.json'
    encoded = json.dumps(report, sort_keys=True, indent=2) + '\n'
    if args.check:
        assert target.read_text() == source and metadata.read_text() == encoded
    else:
        target.write_text(source)
        metadata.write_text(encoded)
    print('Original sort definitions:', len(report['definitions']), '(SOURCE ONLY; NO CUDA ARITHMETIC)')


if __name__ == '__main__':
    main()
