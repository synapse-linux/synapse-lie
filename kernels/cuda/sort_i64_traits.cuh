/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original PyTorch9186a08b2c NumericUtils.h integral _isnan overload, isolated
 * in the existing sort port namespace. C10_HOST_DEVICE expands here to its
 * CUDA annotations. BSD3 notice: third_party/pytorch-9186a08b2c-candidates/LICENSE. */
#ifndef LIE_CUDA_SORT_I64_TRAITS_CUH
#define LIE_CUDA_SORT_I64_TRAITS_CUH
#include "topk_i64_pinned.cuh"
namespace lie_sort_pinned {namespace at {
template <typename T, std::enable_if_t<std::is_integral_v<T>, int> = 0>
inline __host__ __device__ bool _isnan(T /*val*/) {
  return false;
}
}}
#endif
