#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Materialize original ReduceOp and BF16/F64/I64 numerical dependencies.

No ATen runtime is included. All selected definitions are byte-preserved; the
single kernel declaration receives an immutable guard and uniform early return.
The I64 sum wrapper encloses the unchanged original sum lambda expression.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path
import re

PIN='9186a08b2c12b534aa935ca92e3f94834939c06a'


def generate(root):
    path=root/'tools/tensorfold-v061/extract-pytorch-topk.py'
    spec=importlib.util.spec_from_file_location('reduce_definitions',path)
    module=importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    reference=root/'third_party/pytorch-9186a08b2c-candidates'
    inventory=json.loads((reference/'source.json').read_text())
    assert inventory['commit']==PIN
    records=[]

    def take(path,needle,kernel=False,until=None):
        payload=(reference/path).read_bytes()
        assert len(payload)==inventory['files'][path]['bytes']
        assert hashlib.sha256(payload).hexdigest()==inventory['files'][path]['sha256'],path
        source=payload.decode()
        if until is None:
            original=module.definition(source,needle)
        else:
            # ReduceOp has alternative preprocessor loop-open declarations
            # sharing one closing brace. Preserve BOTH branches verbatim;
            # counting all raw braces would overrun the class into ATen
            # runtime launchers. Its next pinned top-level declaration is an
            # explicit boundary, not a rewritten/preprocessed method body.
            start=source.index(needle)
            end=source.index(until,start)
            original=source[start:end].rstrip()
            assert original.endswith('};'),needle
        result=original
        if kernel:
            function=re.search(r'__global__\s+void\s+',result).start()
            opened=result.index('(',function)
            result=result[:opened+1]+'const uint32_t *lie_guard, '+result[opened+1:]
            body=result.index('{',opened)
            result=result[:body+1]+'\n  if (*lie_guard) return;\n'+result[body+1:]
        records.append({'path':path,'needle':needle,'kernel_guard_added':kernel,
                        'original_sha256':hashlib.sha256(original.encode()).hexdigest(),
                        'materialized_sha256':hashlib.sha256(result.encode()).hexdigest()})
        return result+'\n'

    header='''/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Generated from official PyTorch9186a08b2c by extract-pytorch-reduce.py.
 * BSD3 notice: third_party/pytorch-9186a08b2c-candidates/LICENSE.
 * Complete original ReduceOp/numerical definitions; no ATen runtime.
 * C17 owns geometry/resource/submission. All upstream types stay private. */
#ifndef LIE_CUDA_REDUCE_PINNED_CUH
#define LIE_CUDA_REDUCE_PINNED_CUH
#include <cuda_runtime.h>
#include <thrust/pair.h>
#include <array>
#include <tuple>
#include <type_traits>
#include <optional>
#include <algorithm>
#include <cstdint>
#include <climits>
#include <limits>
#include <cmath>
#include <cassert>
#ifdef USE_ROCM
#error This selected reduction port preserves the original NVIDIA path
#endif
#define C10_HOST_DEVICE __host__ __device__
#define C10_DEVICE __device__
#define C10_WARP_SIZE 32
#define C10_LAUNCH_BOUNDS_2(a,b) __launch_bounds__(a,b)
#define GPU_LAMBDA __host__ __device__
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
  if(__builtin_expect(!(cond),0)) { \\
    __assert_fail(#cond,__FILE__,static_cast<unsigned int>(__LINE__),__func__); \\
  }
namespace lie_reduce_pinned {
'''
    traits='aten/src/ATen/detail/FunctionTraits.h'
    for needle in ('template <typename T>\nstruct function_traits :',
                   'template <typename ClassType, typename T>\nstruct function_traits<T ClassType::*>',
                   'template <typename ClassType, typename ReturnType, typename... Args>\nstruct function_traits<ReturnType(ClassType::*)(Args...) const>',
                   'template <typename T>\nstruct function_traits<T&>',
                   'template <typename T>\nstruct function_traits<T*>',
                   'template <typename ReturnType, typename... Args>\nstruct function_traits<ReturnType(Args...)>',
                   'template <typename T>\nstruct binary_function_traits'):
        header+=take(traits,needle)
    device='aten/src/ATen/cuda/DeviceUtils.cuh'
    header+=take(device,'template <typename T>\n__device__ __forceinline__ T WARP_SHFL_DOWN(')
    header+='namespace c10 {namespace detail {\n'
    header+=take('c10/util/Load.h','template <typename T>\nstruct LoadImpl')
    header+='}\n'
    header+=take('c10/util/Load.h','template <typename scalar_t>\nC10_HOST_DEVICE constexpr scalar_t load(')
    header+='}\nnamespace at {\n'
    header+=take('aten/src/ATen/NumericUtils.h','template <typename T, std::enable_if_t<std::is_floating_point_v<T>, int> = 0>\ninline C10_HOST_DEVICE bool _isnan(')
    header+='namespace cuda {inline int warp_size() {return 32;}\nnamespace detail {\n'
    divider='aten/src/ATen/cuda/detail/IntegerDivider.cuh'
    for needle in ('template <typename Value>\nstruct DivMod',
                   'template <typename Value>\nstruct IntDivider',
                   'template <>\nstruct IntDivider<unsigned int>'):
        header+=take(divider,needle)
    header+='} }\nnamespace native {\nconstexpr int MAX_DIMS=25;\n'
    header+=take('aten/src/ATen/cuda/detail/OffsetCalculator.cuh','template <int NARGS, typename index_t = uint32_t, bool signed_strides = false>\nstruct OffsetCalculator')
    header+='namespace memory {\n'
    memory='aten/src/ATen/native/cuda/MemoryAccess.cuh'
    header+=take(memory,'template<typename scalar_t, int vec_size>\nstruct alignas(sizeof(scalar_t) * vec_size) aligned_vector')
    header+=take(memory,'template <int vec_size, typename scalar_t>\n__device__ aligned_vector<scalar_t, vec_size> load_vector(')
    header+='}\nnamespace detail {template<class T,class I>using pair=thrust::pair<T,I>;\n'
    shared='aten/src/ATen/native/SharedReduceOps.h'
    for needle in ('template <typename scalar_t>\nstruct GreaterOrNan',
                   'template <typename comp_t>\nstruct MinMaxReductionOps',
                   'template <typename comp_t>\nstruct ArgReductionOps'):
        header+=take(shared,needle)
    header+='}\n'
    header+=take(shared,'template <typename scalar_t>\nstruct ArgMaxOps')
    header+=take(shared,'template <typename scalar_t>\nstruct MaxOps')
    header+=take('aten/src/ATen/native/cuda/ReduceMaxValuesKernel.cu','template <typename acc_t>\nstruct MaxNanFunctor')
    reduce='aten/src/ATen/native/cuda/Reduce.cuh'
    for needle in ('static inline int64_t div_up(',
                   'static inline int last_pow2(',
                   'C10_HOST_DEVICE static void reduce_fraction(',
                   'template <typename T>\nstruct mnt_wrapper',
                   'struct ReduceConfig {',
                   'template <typename out_scalar_t, typename func_t>\nstruct func_wrapper_t',
                   'template <typename scalar_t, typename func_t>\nfunc_wrapper_t<scalar_t, func_t> func_wrapper('):
        header+=take(reduce,needle)
    header+=take(reduce,'template <typename scalar_t, typename ops_t, typename index_t, typename out_scalar_t=scalar_t, int vt0=4, int input_vec_size=vt0>\nstruct ReduceOp',
                 until='\ntemplate<int max_threads, typename R>\nstatic void launch_reduce_kernel(')
    header+=take(reduce,'template<int nt, int output_vec_size, typename R>\nC10_LAUNCH_BOUNDS_2(nt, 4)',True)
    expression=take('aten/src/ATen/native/cuda/ReduceSumProdKernel.cu','[] GPU_LAMBDA(acc_t a, acc_t b) -> acc_t ')
    # nvcc requires an explicitly typed parent for extended device lambdas.
    # Invoke a HOST submission callback; keep the original lambda byte-exact.
    header+='template<class acc_t,class Callback>void with_original_sum_ops(const Callback &submit) {\n  const auto sum_combine='+expression.rstrip()+'\n  submit(func_wrapper<acc_t>(sum_combine));\n}\n'
    header+='''} } }
#undef CUDA_KERNEL_ASSERT
#undef TORCH_CHECK
#undef GPU_LAMBDA
#undef C10_LAUNCH_BOUNDS_2
#undef C10_WARP_SIZE
#undef C10_DEVICE
#undef C10_HOST_DEVICE
#endif
'''
    for forbidden in ('TensorIterator','launch_reduce_kernel(', 'launch_jitted_reduce_kernel(',
                      'AccumulationBuffer','CUDACachingAllocator','getCurrentCUDAStream'):
        assert forbidden not in header,forbidden
    report={'schema':1,'upstream_commit':PIN,'definitions':records,
            'header_sha256':hashlib.sha256(header.encode()).hexdigest(),
            'cuda_compiled':False,'gpu_arithmetic_tested':False,'whole_algorithm_parity':False}
    return header,report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    args=parser.parse_args()
    root=Path(__file__).resolve().parents[2]
    header,report=generate(root)
    target=root/'kernels/cuda/reduce_pinned.cuh'
    metadata=root/'kernels/cuda/reduce_pinned.json'
    encoded=json.dumps(report,indent=2,sort_keys=True)+'\n'
    if args.check:
        assert target.read_text()==header
        assert metadata.read_text()==encoded
    else:
        target.write_text(header)
        metadata.write_text(encoded)
    print('Original reduction definitions:',len(report['definitions']),'(SOURCE ONLY; NO CUDA ARITHMETIC)')


if __name__=='__main__':
    main()
