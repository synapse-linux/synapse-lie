/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original PyTorch9186a08b2c SortingRadixSelect.cuh signed-I64 trait.
 * BSD3 notice: third_party/pytorch-9186a08b2c-candidates/LICENSE.
 * Adds the original specialization to the existing isolated numerical port;
 * no floating conversion, new selection tree or ATen runtime. */
#ifndef LIE_CUDA_TOPK_I64_PINNED_CUH
#define LIE_CUDA_TOPK_I64_PINNED_CUH
#include "topk_pinned.cuh"
namespace lie_topk_pinned {namespace at {namespace native {
template <>
struct TopKTypeConfig<int64_t> {
  typedef uint64_t RadixType;

  static inline __device__ RadixType convert(int64_t v) {
    static_assert(sizeof(int64_t) == 8, "");
    return 9223372036854775808ull + v;
  }

  static inline __device__ int64_t deconvert(RadixType v) {
    return v - 9223372036854775808ull;
  }
};
}}}
#endif
