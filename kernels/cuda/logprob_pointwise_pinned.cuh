/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original PyTorch9186a08b2c logprob worklets. Original BSD3 notices:
 * third_party/pytorch-9186a08b2c-{candidates,logprobs}/LICENSE.
 * Original numerical bodies unchanged; arange uniform execution guard only.
 * Include after the private raw-pointwise launch function; no ATen runtime. */
#ifndef LIE_CUDA_LOGPROB_POINTWISE_PINNED_CUH
#define LIE_CUDA_LOGPROB_POINTWISE_PINNED_CUH
namespace lie_pointwise_pinned { namespace logprob {
enum class OpType {GE, GT, LE, LT};
template<typename scalar_t>
struct CompareFunctor{
  constexpr CompareFunctor(OpType op): op_(op) {};
  OpType op_;
  __device__ __forceinline__ bool operator() (scalar_t a, scalar_t b) const {
    if (op_ == OpType::GE) {
      return a >= b;
    } else if (op_ == OpType::GT) {
      return a > b;
    } else if (op_ == OpType::LE) {
      return a <= b;
    } else { //LT
      return a < b;
    }
  }
};
enum class EqOpType {EQ, NE};
template<typename scalar_t>
struct CompareEqFunctor{
  CompareEqFunctor(EqOpType op): op_(op) {}
  const EqOpType op_;
  __device__ __forceinline__ bool operator() (scalar_t a, scalar_t b) const {
    if (op_ == EqOpType::EQ) {
      return a == b;
    } else { //NE
      return a != b;
    }

  }
 };
template<typename scalar_t>
struct BitwiseOrFunctor {
  __device__ __forceinline__ scalar_t operator()(scalar_t a, scalar_t b) const {
    return a | b;
  }
};
template<typename scalar_t>
struct BitwiseXorFunctor {
  __device__ __forceinline__ scalar_t operator()(scalar_t a, scalar_t b) const {
    return a ^ b;
  }
};
template <typename arg1_t, typename arg2_t, typename return_t, typename func_t>
struct BinaryFunctor {
  __device__ return_t operator()(arg1_t a, arg2_t b) const {
    return f(a, b);
  }
  BinaryFunctor(func_t f_): f(f_) {}
  private:
    func_t f;
};
template<class scalar_t>
cudaError_t copy_original(const lie_cuda_logprob_pointwise_args *a,const lie_cuda_logprob_pointwise_sizes *z) {
    auto f_original=[] GPU_LAMBDA(scalar_t x) { return x; };
    return launch_raw(a,z,f_original);
}
template<class scalar_t>
cudaError_t less_zero_original(const lie_cuda_logprob_pointwise_args *a,const lie_cuda_logprob_pointwise_sizes *z) {
    const CompareFunctor<scalar_t> f(OpType::LT);const scalar_t rhs=0;
    auto f_original=[=] GPU_LAMBDA (scalar_t lhs) -> bool {
    return f(lhs, rhs);
  };
    return launch_raw(a,z,f_original);
}
template<class scalar_t>
cudaError_t not_bits_original(const lie_cuda_logprob_pointwise_args *a,const lie_cuda_logprob_pointwise_sizes *z) {
    auto f_original=[]GPU_LAMBDA(scalar_t a) -> scalar_t {
        return ~a;
      };
    return launch_raw(a,z,f_original);
}
template<class scalar_t>
cudaError_t shift_original(const lie_cuda_logprob_pointwise_args *a,const lie_cuda_logprob_pointwise_sizes *z) {
    auto f_original=[]GPU_LAMBDA(scalar_t a, scalar_t b) -> scalar_t {
        constexpr scalar_t max_shift = sizeof(scalar_t) * CHAR_BIT;
        if ((static_cast<std::make_signed_t<scalar_t>>(b) < 0) || (b >= max_shift)) {
          return 0;
        }
        return static_cast<std::make_unsigned_t<scalar_t>>(a) << b;
    };
    auto unary=at::native::BUnaryFunctor<scalar_t,scalar_t,scalar_t,decltype(f_original)>(f_original,32);
    return launch_raw(a,z,unary);
}
template<class scalar_t>
cudaError_t where_original(const lie_cuda_logprob_pointwise_args *a,const lie_cuda_logprob_pointwise_sizes *z) {
    auto f_original=[=] GPU_LAMBDA (bool cond_val, scalar_t self_val, scalar_t other_val) -> scalar_t {
          return cond_val ? self_val : other_val;
        };
    return launch_raw(a,z,f_original);
}
namespace range {
constexpr int num_threads() {
  return C10_WARP_SIZE * 2;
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
inline cudaError_t arange_original(const lie_cuda_logprob_pointwise_args *a,const lie_cuda_logprob_pointwise_sizes *z) {
    using scalar_t=int64_t;using accscalar_t=int64_t;
    const accscalar_t xstart=0,xstep=1;
    auto f=[xstart, xstep]GPU_LAMBDA(int64_t ind) -> scalar_t {
        accscalar_t inc = xstep * static_cast<accscalar_t>(ind);
        accscalar_t val = xstart + inc;
        return static_cast<scalar_t>(val);
    };
    elementwise_kernel_with_index<int><<<z->grid_x,num_threads(),0,(cudaStream_t)a->stream>>>(
        (const uint32_t *)a->guard.data,(int)z->elements,f,(int64_t *)a->output.data);
    return cudaGetLastError();
}
}
}}
#endif
