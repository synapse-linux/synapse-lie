/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Generated original Torch9186a08b2c grammar worklets; retained BSD3 notices.
 * No fused mask, ATen runtime or CPU numerical path. */
#ifndef LIE_CUDA_GRAMMAR_WORKLETS_CUH
#define LIE_CUDA_GRAMMAR_WORKLETS_CUH
#define LIE_ORIGINAL_GRAMMAR_CAST_LEGACY [=] GPU_LAMBDA(int idx) { \
      auto offsets = offset_calc.get(idx); \
      void* out = data[0] + offsets[0]; \
      arg0_t result = invoke(f, &data[1], &offsets[1], &dtypes[1], 1); \
      c10::cast_and_store<arg0_t>(dtypes[0], out, result); \
    }
namespace lie_grammar_pointwise_pinned { namespace grammar {
template<typename scalar_t>
struct BitwiseAndFunctor {
  __device__ __forceinline__ scalar_t operator()(scalar_t a, scalar_t b) const {
    return a & b;
  }
};
inline cudaError_t shift_original(const lie_cuda_grammar_point_args *a,const lie_cuda_grammar_point_sizes *z) {
using scalar_t=uint8_t;
    auto f=[]GPU_LAMBDA(scalar_t a, scalar_t b) -> scalar_t {
        // right shift value to retain sign bit for signed and no bits for unsigned
        constexpr scalar_t max_shift = sizeof(scalar_t) * CHAR_BIT - std::is_signed_v<scalar_t>;
        if ((static_cast<std::make_signed_t<scalar_t>>(b) < 0) || (b >= max_shift)) {
          return a >> max_shift;
        }
        return a >> b;
    };
    return launch_grammar(a,z,f);
}
inline cudaError_t and_original(const lie_cuda_grammar_point_args *a,const lie_cuda_grammar_point_sizes *z) {

    auto f=at::native::BUnaryFunctor<uint8_t,uint8_t,uint8_t,BitwiseAndFunctor<uint8_t>>(BitwiseAndFunctor<uint8_t>(),1);
    return launch_grammar(a,z,f);
}
inline cudaError_t bool_not_original(const lie_cuda_grammar_point_args *a,const lie_cuda_grammar_point_sizes *z) {

    auto f=[]GPU_LAMBDA(bool a) {
      return !a;
    };
    return launch_grammar(a,z,f);
}
inline cudaError_t copy_bool_original(const lie_cuda_grammar_point_args *a,const lie_cuda_grammar_point_sizes *z) {
using scalar_t=bool;
    auto f=[] GPU_LAMBDA(scalar_t x) { return x; };
    return launch_grammar(a,z,f);
}
inline cudaError_t copy_bf16_original(const lie_cuda_grammar_point_args *a,const lie_cuda_grammar_point_sizes *z) {
using scalar_t=c10::BFloat16;
    auto f=[] GPU_LAMBDA(scalar_t x) { return x; };
    return launch_grammar(a,z,f);
}
inline cudaError_t masked_fill_original(const lie_cuda_grammar_point_args *a,const lie_cuda_grammar_point_sizes *z) {
using scalar_t=c10::BFloat16;const scalar_t value_=scalar_t(-INFINITY);
    auto f=[value_] GPU_LAMBDA(scalar_t self, bool mask) -> scalar_t {
              if (mask) {
                return value_;
              }
              return self;
            };
    return launch_grammar(a,z,f);
}
namespace range {
constexpr int num_threads() {
  return 128;
}
constexpr int thread_work_size=1;
constexpr int block_work_size=thread_work_size*num_threads();
template<typename index_t, typename func_t>
C10_LAUNCH_BOUNDS_1(num_threads())
__global__ void elementwise_kernel_with_index(const uint32_t *lie_guard, index_t N, func_t f, typename function_traits<func_t>::result_type *data) {
  if (*lie_guard) return;

  #pragma unroll
  for (int i = 0; i < thread_work_size; i++) {
    index_t idx = block_work_size * blockIdx.x + num_threads() * i + threadIdx.x;
    if (idx < N) {
      data[idx] = f(idx);
    }
  }
}
inline cudaError_t shifts_original(const lie_cuda_grammar_point_args *a,const lie_cuda_grammar_point_sizes *z) {
using scalar_t=uint8_t;using accscalar_t=int64_t;const accscalar_t xstart=0,xstep=1;
auto f=[xstart, xstep]GPU_LAMBDA(int64_t ind) -> scalar_t {
        accscalar_t inc = xstep * static_cast<accscalar_t>(ind);
        accscalar_t val = xstart + inc;
        return static_cast<scalar_t>(val);
    };
    elementwise_kernel_with_index<int><<<z->grid_x,num_threads(),0,(cudaStream_t)a->stream>>>((const uint32_t *)a->guard.data,(int)z->elements,f,(uint8_t *)a->output.data);
    return cudaGetLastError();
}
}}
inline auto original_bool_copy_worklet() {using scalar_t=bool;return [] GPU_LAMBDA(scalar_t x) { return x; };}
}
#endif
