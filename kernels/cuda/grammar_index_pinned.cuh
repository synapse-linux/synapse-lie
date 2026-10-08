/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Original IndexKernel128x4/opaque BF16 numerical body; uniform guard only.
 * BSD3 notices in retained PyTorch source capsules. */
#ifndef LIE_CUDA_GRAMMAR_INDEX_PINNED_CUH
#define LIE_CUDA_GRAMMAR_INDEX_PINNED_CUH
#define C10_LAUNCH_BOUNDS_2(nt,nb) __launch_bounds__(nt,nb)
#define C10_DEVICE __device__
#define CUDA_KERNEL_ASSERT(cond) \
  if(__builtin_expect(!static_cast<bool>(cond),0)) { \
    __assert_fail(#cond,__FILE__,static_cast<unsigned int>(__LINE__),__func__); \
  }
namespace lie_grammar_index_pinned {
constexpr int launch_bound2=4;
template<int nt, int vt, typename func_t>
C10_LAUNCH_BOUNDS_2(nt, launch_bound2)
__global__ void index_elementwise_kernel(const uint32_t *lie_guard, const int64_t N, const func_t f) {
  if (*lie_guard) return;

  const auto tid = threadIdx.x;
  const auto nv = nt * vt;
  auto idx = nv * blockIdx.x + tid;
  #pragma unroll
  for (int i = 0; i < vt; i++) {
    if (idx < N) {
      f(idx);
      idx += nt;
    }
  }
}
template <int N> struct alignas(N) OpaqueType { char data[N]; };
}
#define LIE_ORIGINAL_GRAMMAR_INDEX_GATHER []C10_DEVICE(char* const out_data, const char* const in_data, const int64_t offset) { \
    *reinterpret_cast<scalar_t*>(out_data) = *reinterpret_cast<const scalar_t*>(in_data + offset); \
  }
#define LIE_ORIGINAL_GRAMMAR_INDEX_PUT []C10_DEVICE(char* const out_data, const char* const in_data, const int64_t offset) { \
    *reinterpret_cast<scalar_t*>(out_data + offset) = *reinterpret_cast<const scalar_t*>(in_data); \
  }
#define LIE_ORIGINAL_GRAMMAR_INDEX_LOOP [=]__device__(int idx) { \
    const auto offsets = offset_calc.get(idx); \
    char* const out_data = out_ptr + offsets[0]; \
    const char* const in_data = in_ptr + offsets[1]; \
 \
    int64_t offset = 0; \
    _Pragma("unroll") \
    for (int i = 0; i < num_indices; i++) { \
      int64_t index = *reinterpret_cast<int64_t*>(index_ptrs[i] + offsets[2]); \
      CUDA_KERNEL_ASSERT(-sizes[i] <= index && index < sizes[i] && "index out of bounds"); \
      if (index < 0) { \
        index += sizes[i]; \
      } \
      offset += index * strides[i]; \
    } \
 \
    f(out_data, in_data, offset); \
  }
#endif
