/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original sampling worklets; original BSD3 notice in the pinned capsule.
 * Included after private C17-selected launch_kernel; no Torch runtime. */
#ifndef LIE_CUDA_POINTWISE_WORKLETS_CUH
#define LIE_CUDA_POINTWISE_WORKLETS_CUH
namespace lie_pointwise_pinned {
template<class scalar_t>
cudaError_t copy_original(const lie_cuda_pointwise_args *args,const lie_cuda_pointwise_sizes *sizes) {
    auto f=
[] GPU_LAMBDA(scalar_t x) { return x; }
    ;return launch_kernel(args,sizes,f);
}
template<class scalar_t>
cudaError_t exp_original(const lie_cuda_pointwise_args *args,const lie_cuda_pointwise_sizes *sizes) {
    auto f=
[]GPU_LAMBDA(scalar_t a) -> scalar_t {
        return std::exp(a);
      }
    ;return launch_kernel(args,sizes,f);
}
template<class scalar_t>
cudaError_t floor_original(const lie_cuda_pointwise_args *args,const lie_cuda_pointwise_sizes *sizes) {
    using at::native::floor_wrapper;
    auto f=
[]GPU_LAMBDA(scalar_t a) -> scalar_t {
          return floor_wrapper(a);
        }
    ;return launch_kernel(args,sizes,f);
}
}
#endif
