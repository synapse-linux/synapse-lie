#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Preserve original sampling-path CUDALoops, casts, policies and worklets.

Only three execution kernels gain uniform immutable guards. C17 owns checked
metadata/dispatch/loans. Private type facades admit sampling/checkpoint dtypes;
all numeric method bodies are copied from the recorded official source pin.
--check is source regeneration, not CUDA compilation or numerical acceptance.
"""
import argparse
import hashlib
import importlib.util
import json
from pathlib import Path


def generate(root):
    spec = importlib.util.spec_from_file_location('original', root / 'tools/tensorfold-v061/extract-pytorch-topk.py')
    original = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(original)
    ref = root / 'third_party/pytorch-9186a08b2c-candidates'
    inventory = json.loads((ref / 'source.json').read_text())
    assert inventory['commit'] == original.PIN
    records = []

    def take(path, needle, guard=False, nvidia=False, until=None):
        raw = (ref / path).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == inventory['files'][path]['sha256']
        text = raw.decode()
        if nvidia:
            anchor = '#else\ntemplate <int io_sizes>' if path.endswith('CUDALoops.cuh') else '#else'
            text = text[text.index(anchor):]
        if until:
            start = text.index(needle)
            body = text[start:text.index(until,start)].rstrip()
        else:
            body = original.definition(text, needle)
        result = body
        if guard:
            start = result.index('(', result.index('__global__'))
            separator = '' if result[start + 1:start + 2] == '\n' else ' '
            result = result[:start + 1] + 'const uint32_t *lie_guard,' + separator + result[start + 1:]
            opened = result.index('{', start)
            result = result[:opened + 1] + '\n  if (*lie_guard) return;\n' + result[opened + 1:]
        records.append({'path': path, 'needle': needle, 'nvidia_section': nvidia, 'bounded_by': until,
                        'kernel_guard_added': guard,
                        'original_sha256': hashlib.sha256(body.encode()).hexdigest(),
                        'materialized_sha256': hashlib.sha256(result.encode()).hexdigest()})
        return result + '\n'

    def aten(path, needle, **kwargs):
        return take('aten/src/ATen/' + path, needle, **kwargs)

    header = '''/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Generated from PyTorch9186a08b2c. Original BSD3 notice:
 * third_party/pytorch-9186a08b2c-candidates/LICENSE.
 * Sampling-path numerical bodies unchanged; uniform execution guards and one
 * E4M3FN checkpoint-scalar source cast added to the original copy path.
 * NO Torch/ATen runtime. Cast domain also includes checkpoint scalar dtypes. */
#ifndef LIE_CUDA_POINTWISE_PINNED_CUH
#define LIE_CUDA_POINTWISE_PINNED_CUH
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <tuple>
#include <type_traits>
#include <utility>
#ifdef USE_ROCM
#error This pointwise port retains the original NVIDIA path
#endif
#define C10_HOST_DEVICE __host__ __device__
#define C10_DEVICE __device__
#define GPU_LAMBDA __host__ __device__
#define C10_ALWAYS_INLINE inline __attribute__((always_inline))
#define C10_RESTRICT __restrict__
#define C10_WARP_SIZE 32
#define C10_LAUNCH_BOUNDS_1(nt) __launch_bounds__(nt)
#define C10_LAUNCH_BOUNDS_2(nt,nb) __launch_bounds__(nt,nb)
#define __ubsan_ignore_undefined__
#define TORCH_CHECK(cond,...) assert(cond)
#define C10_DIAGNOSTIC_PUSH_AND_IGNORED_IF_DEFINED(x)
#define C10_DIAGNOSTIC_POP()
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
namespace lie_pointwise_pinned {
'''
    for needle in ('template <typename T>\nstruct function_traits',
                   'template <typename ClassType, typename T>\nstruct function_traits',
                   'template <typename ClassType, typename ReturnType, typename... Args>\nstruct function_traits',
                   'template <typename T>\nstruct function_traits<T&>',
                   'template <typename T>\nstruct function_traits<T*>',
                   'template <typename ReturnType, typename... Args>\nstruct function_traits'):
        header += aten('detail/FunctionTraits.h', needle)
    header += 'namespace c10 {\n'
    header += take('torch/headeronly/util/bit_cast.h', 'template <class To, class From>')
    bf16 = 'torch/headeronly/util/BFloat16.h'
    header += take(bf16, 'struct alignas(2) BFloat16 {')
    header += 'namespace detail {\n'
    header += take(bf16, 'inline C10_HOST_DEVICE float f32_from_bits(')
    # Alternative preprocessor branches open the same if-statement. Raw brace
    # counting crosses its actual end; retain the exact original bounded block.
    header += take(bf16, 'inline C10_HOST_DEVICE uint16_t round_to_nearest_even(',
                   until='\n\n} // namespace detail')
    header += '}\n'
    for needle in ('inline C10_HOST_DEVICE BFloat16::BFloat16(float value)',
                   'inline C10_HOST_DEVICE BFloat16::operator float() const'):
        header += take(bf16, needle)
    header += '#if defined(__CUDACC__)\n'
    for needle in ('inline C10_HOST_DEVICE BFloat16::BFloat16(const __nv_bfloat16& value)',
                   'inline C10_HOST_DEVICE BFloat16::operator __nv_bfloat16() const'):
        header += take(bf16, needle)
    header += '#endif\n'
    header += '''// Private CUDA F16 storage facade for original DynamicCast. Same float
// intermediate and round-to-nearest CUDA conversions; no upstream Half ABI.
struct alignas(2) Half {
    uint16_t x;
    C10_HOST_DEVICE Half(float value) {
        __half h=__float2half_rn(value);x=*reinterpret_cast<const uint16_t*>(&h);
    }
    C10_HOST_DEVICE operator float() const {
        return __half2float(*reinterpret_cast<const __half*>(&x));
    }
};
// Private recorded ScalarType values; no upstream type crosses C ABI.
enum class ScalarType:uint8_t {Byte=0,Char=1,Short=2,Int=3,Long=4,Half=5,Float=6,Double=7,Bool=11,BFloat16=15,Float8_e4m3fn=24,UInt16=27,UInt32=28,UInt64=29};
inline uint32_t elementSize(ScalarType t) {
    switch(t) {
    case ScalarType::Half:case ScalarType::BFloat16:case ScalarType::Short:case ScalarType::UInt16:return 2;
    case ScalarType::Int:case ScalarType::Float:case ScalarType::UInt32:return 4;
    case ScalarType::Bool:case ScalarType::Byte:case ScalarType::Char:case ScalarType::Float8_e4m3fn:return 1;
    default:return 8;
    }
}
template<class T>struct is_complex:std::false_type {};
namespace detail {
'''
    header += take('c10/util/Load.h', 'template <typename T>\nstruct LoadImpl')
    header += '}\n'
    for needle in ('template <typename T>\nC10_HOST_DEVICE constexpr T load(const void* src)',
                   'template <typename scalar_t>\nC10_HOST_DEVICE constexpr scalar_t load(const scalar_t* src)'):
        header += take('c10/util/Load.h', needle)
    for needle in ('template <typename dest_t, typename src_t>\nstruct needs_real',
                   'template <bool, typename src_t>\nstruct maybe_real',
                   'template <typename dest_t, typename src_t>\nC10_HOST_DEVICE __ubsan_ignore_undefined__',
                   'template <typename dest_t, typename src_t>\nstruct static_cast_with_inter_type',
                   'template <typename To, typename From>\nC10_HOST_DEVICE To convert('):
        header += take('c10/util/TypeCast.h', needle)
    header += '''// Original DynamicCast methods over the admitted sampling/checkpoint domain.
#define AT_FORALL_SCALAR_TYPES_WITH_COMPLEX(_) \\
 _(bool,Bool) _(uint8_t,Byte) _(int8_t,Char) _(int16_t,Short) _(c10::Half,Half) \\
 _(int32_t,Int) _(int64_t,Long) _(float,Float) _(double,Double) _(c10::BFloat16,BFloat16)
#define ERROR_UNSUPPORTED_CAST CUDA_KERNEL_ASSERT(false);
#define FETCH_AND_CAST_CASE(type,scalartype) \\
 case ScalarType::scalartype:return c10::convert<dest_t>(c10::load<type>(ptr));
#define CAST_AND_STORE_CASE(type,scalartype) \\
 case ScalarType::scalartype:*(type*)ptr=c10::convert<type>(value);return;
'''
    fetch = take('c10/core/DynamicCast.h',
                 'template <typename dest_t>\nC10_HOST_DEVICE inline dest_t fetch_and_cast(')
    original_case = '    AT_FORALL_SCALAR_TYPES_WITH_COMPLEX(FETCH_AND_CAST_CASE)\n'
    extra_case = '''    case ScalarType::Float8_e4m3fn: {
      // E4M3FN finite values map exactly to F32. The two 0x?f codes are NaN.
      const uint8_t bits=c10::load<uint8_t>(ptr);
      const uint32_t exponent=(bits>>3)&15u,mantissa=bits&7u;
      const float value=(bits&127u)==127u?c10::bit_cast<float>(uint32_t{0x7fc00000u}):
          (exponent?ldexpf((float)(8u+mantissa),(int)exponent-10):ldexpf((float)mantissa,-9));
      return c10::convert<dest_t>((bits&128u)?-value:value);
    }
'''
    assert fetch.count(original_case) == 1
    fetch = fetch.replace(original_case, original_case + extra_case)
    records[-1]['materialized_sha256'] = hashlib.sha256(fetch.rstrip('\n').encode()).hexdigest()
    records[-1]['lie_extension'] = 'E4M3FN checkpoint scalar source cast; original DynamicCast body otherwise retained'
    header += fetch
    header += take('c10/core/DynamicCast.h',
                   'template <typename src_t>\nC10_HOST_DEVICE inline void cast_and_store(')
    header += '''#undef CAST_AND_STORE_CASE
#undef FETCH_AND_CAST_CASE
#undef ERROR_UNSUPPORTED_CAST
#undef AT_FORALL_SCALAR_TYPES_WITH_COMPLEX
}
namespace at {
using ScalarType=c10::ScalarType;
template<class T>using opmath_type=T;
namespace cuda {namespace detail {
'''
    for needle in ('template <typename Value>\nstruct DivMod',
                   'template <typename Value>\nstruct IntDivider',
                   'template <>\nstruct IntDivider<unsigned int>'):
        header += aten('cuda/detail/IntegerDivider.cuh', needle)
    header += '}}}\nconstexpr int MAX_DIMS=25;\n'
    for needle in ('template <int NARGS, typename index_t = uint32_t, bool signed_strides = false>',
                   'template <int NARGS, typename index_t = uint32_t>\nstruct TrivialOffsetCalculator'):
        header += aten('cuda/detail/OffsetCalculator.cuh', needle)
    header += '''// Dtype-only facade for original loader/storer constructors. No allocation,
// TensorIterator runtime, payload access, GPU query or host shape reordering.
struct TensorIteratorBase {
    int inputs;std::array<at::ScalarType,4> types;
    int ninputs()const{return inputs;}int noutputs()const{return 1;}
    at::ScalarType dtype(int i)const{return types[i];}
};
namespace at {namespace native {
'''
    header += aten('native/cuda/thread_constants.h', 'constexpr uint32_t num_threads()', nvidia=True)
    memory = 'native/cuda/MemoryAccess.cuh'
    header += 'namespace memory {namespace detail {\n'
    for needle in ('template<template<int i> typename func, int end, int current=0>',
                   'template<template<int i> typename func, int end>\nstruct static_unroll',
                   'template<int arg_index>\nstruct vectorized_load_helper',
                   'template<int arg_index>\nstruct unroll_load_helper'):
        header += aten(memory, needle)
    header += '}\n'
    for needle in ('struct LoadWithoutCast {', 'template <int N>\nstruct LoadWithCast',
                   'struct StoreWithoutCast {', 'template <int N = 1>\nstruct StoreWithCast',
                   'template<typename scalar_t, int vec_size>\nstruct alignas(',
                   'template <int vec_size, typename scalar_t>\n__device__ aligned_vector<scalar_t, vec_size> load_vector('):
        header += aten(memory, needle)
    header += 'namespace policies {\n'
    header += aten(memory, 'template <\n    int num_threads,\n    typename data_t,')
    # Preserve the original alias exactly, including its default num_outputs.
    raw = (ref / ('aten/src/ATen/' + memory)).read_text()
    start = raw.index('template <\n    typename data_t,\n    typename inp_calc_t,', raw.index('struct unroll_base'))
    end = raw.index(';', start) + 1
    alias = raw[start:end]
    records.append({'path': 'aten/src/ATen/' + memory, 'needle': 'using unroll = unroll_base',
                    'nvidia_section': False, 'kernel_guard_added': False,
                    'original_sha256': hashlib.sha256(alias.encode()).hexdigest(),
                    'materialized_sha256': hashlib.sha256(alias.encode()).hexdigest()})
    header += alias + '\n'
    header += aten(memory, 'template <int vec_size, typename data_t, int elems_per_thread>')
    header += '}}\n'
    header += aten('native/cuda/Loops.cuh', 'template <bool reverted_idx = false, typename func_t, typename policy_t>')
    cudaloops = 'native/cuda/CUDALoops.cuh'
    for needle in ('template <typename args_t, size_t... Is>\nconstexpr auto sum_of_sizes(',
                   'template <int io_sizes>\nconstexpr auto elems_per_thread()',
                   'template <int io_sizes>\nconstexpr auto io_block_work_size()',
                   'template <typename func_t>\nconstexpr auto calc_io_size()'):
        header += aten(cudaloops, needle, nvidia='elems_per_thread' in needle)
    header += aten(cudaloops, 'template <int vec_size, typename func_t, typename array_t>\nC10_LAUNCH_BOUNDS_1(num_threads())', guard=True)
    header += aten(cudaloops, 'template <\n    typename func_t,\n    typename array_t,\n    int elems_per_thread,', guard=True)
    header += aten(cudaloops, 'template <int nt, int vt, typename func_t>\nC10_LAUNCH_BOUNDS_2(nt, 4)', guard=True)
    for needle in ('template <typename traits, typename func_t, typename index_t, size_t... INDEX>',
                   'template <\n    typename func_t,\n    typename index_t,\n    typename traits = function_traits<func_t>>'):
        header += aten(cudaloops, needle)
    for needle in ('template<typename arg1_t, typename arg2_t, typename return_t, typename func_t>\nstruct AUnaryFunctor',
                   'template<typename arg1_t, typename arg2_t, typename return_t, typename func_t>\nstruct BUnaryFunctor'):
        header += aten('native/cuda/Loops.cuh', needle)
    header += 'namespace binary_internal {\n'
    header += aten('native/cuda/BinaryInternal.h', 'template <typename T>\nstruct MulFunctor')
    header += '}namespace ufunc {\n'
    header += aten('native/ufunc/add.h', 'template <typename T>\nC10_HOST_DEVICE C10_ALWAYS_INLINE T add(')
    header += '}\n'
    header += aten('native/cuda/FillKernel.cu', 'template<typename scalar_t>\nstruct FillFunctor')
    header += aten('native/cuda/UnaryFractionKernels.cu', 'template <typename scalar_t>\n__host__ __device__ static inline scalar_t floor_wrapper(')
    header += '}}}\n#endif\n'
    worklets = '''/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original sampling worklets; original BSD3 notice in the pinned capsule.
 * Included after private C17-selected launch_kernel; no Torch runtime. */
#ifndef LIE_CUDA_POINTWISE_WORKLETS_CUH
#define LIE_CUDA_POINTWISE_WORKLETS_CUH
namespace lie_pointwise_pinned {
template<class scalar_t>
cudaError_t copy_original(const lie_cuda_pointwise_args *args,const lie_cuda_pointwise_sizes *sizes) {
    auto f=
'''
    worklets += aten('native/cuda/Copy.cu', '[] GPU_LAMBDA(scalar_t x)')
    worklets += '''    ;return launch_kernel(args,sizes,f);
}
template<class scalar_t>
cudaError_t exp_original(const lie_cuda_pointwise_args *args,const lie_cuda_pointwise_sizes *sizes) {
    auto f=
'''
    worklets += aten('native/cuda/UnaryOpsKernel.cu', '[]GPU_LAMBDA(scalar_t a) -> scalar_t {\n        return std::exp(a);')
    worklets += '''    ;return launch_kernel(args,sizes,f);
}
template<class scalar_t>
cudaError_t floor_original(const lie_cuda_pointwise_args *args,const lie_cuda_pointwise_sizes *sizes) {
    using at::native::floor_wrapper;
    auto f=
'''
    worklets += aten('native/cuda/UnaryFractionKernels.cu', '[]GPU_LAMBDA(scalar_t a) -> scalar_t {\n          return floor_wrapper(a);')
    worklets += '''    ;return launch_kernel(args,sizes,f);
}
}
#endif
'''
    legacy_lambda = aten(cudaloops, '[=] GPU_LAMBDA(int idx) {\n    auto offsets = offset_calc.get(idx);')
    # Keep the original lambda as a macro expression to instantiate inside the
    # explicit-return namespace-level launch function, as nvcc requires.
    lines = legacy_lambda.rstrip().splitlines()
    separator = ' ' + chr(92) + chr(10)
    legacy_macro = '#define LIE_ORIGINAL_POINTWISE_LEGACY ' + separator.join(lines) + '\n'
    header = header[:-len('#endif\n')] + legacy_macro + '#endif\n'
    for forbidden in ('CUDACachingAllocator', 'getCurrentCUDAStream', 'getDeviceProperties', 'TensorBase'):
        assert forbidden not in header
    return header, worklets, {'schema': 1, 'upstream_commit': original.PIN, 'definitions': records,
                    'header_sha256': hashlib.sha256(header.encode()).hexdigest(),
                    'worklets_sha256': hashlib.sha256(worklets.encode()).hexdigest(),
                    'cast_domain': ['BOOL', 'U8', 'I8', 'U16', 'I16', 'F16', 'BF16', 'U32', 'I32', 'F32', 'U64', 'I64', 'F64', 'F8_E4M3FN'],
                    'guarded_execution_kernels': 3, 'cuda_compiled': False,
                    'gpu_arithmetic_tested': False, 'main_sampler_selected': False,
                    'whole_algorithm_parity': False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[2]
    source, worklets, report = generate(root)
    target = root / 'kernels/cuda/pointwise_pinned.cuh'
    target_worklets = root / 'kernels/cuda/pointwise_worklets.cuh'
    metadata = root / 'kernels/cuda/pointwise_pinned.json'
    encoded = json.dumps(report, sort_keys=True, indent=2) + '\n'
    if args.check:
        assert target.read_text() == source and target_worklets.read_text() == worklets and metadata.read_text() == encoded
    else:
        target.write_text(source)
        target_worklets.write_text(worklets)
        metadata.write_text(encoded)
    print('Original pointwise definitions:', len(report['definitions']), '(SOURCE ONLY; NO CUDA ARITHMETIC)')


if __name__ == '__main__':
    main()
