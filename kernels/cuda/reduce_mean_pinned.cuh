/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Complete original MeanOps in SharedReduceOps.h at PyTorch9186a08b2c.
 * Original BSD3 notice and source remain in the candidates capsule. Include
 * after reduce_launch.cuh; previously materialized reduction bodies unchanged. */
#ifndef LIE_CUDA_REDUCE_MEAN_PINNED_CUH
#define LIE_CUDA_REDUCE_MEAN_PINNED_CUH
#define C10_DEVICE __device__
namespace lie_reduce_pinned {namespace at {namespace native {
template <typename scalar_t, typename acc_t=scalar_t, typename factor_t=acc_t, typename out_t = acc_t>
struct MeanOps {
  factor_t factor;

  inline C10_DEVICE acc_t reduce(acc_t a, scalar_t b, int64_t /*idx*/) const {
    return combine(a, static_cast<acc_t>(b));
  }

  inline C10_DEVICE acc_t combine(acc_t a, acc_t b) const {
    return a + b;
  }

  inline C10_DEVICE out_t project(acc_t a) const {
    return a * factor;
  }

  static C10_DEVICE acc_t translate_idx(acc_t acc, int64_t /*base_idx*/) {
    return acc;
  }

#if defined(__CUDACC__) || defined(__HIPCC__)
  inline C10_DEVICE acc_t warp_shfl_down(acc_t data, int offset) const {
    return WARP_SHFL_DOWN(data, offset);
  }
#endif

  MeanOps(factor_t factor): factor(factor) {
  }
};
}}}
#undef C10_DEVICE
#endif
