/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Generated from PyTorch9186a08b2c. Original BSD3 notice:
 * third_party/pytorch-9186a08b2c-candidates/LICENSE.
 * Original I64 gather arithmetic unchanged; uniform kernel guard only.
 * NO Torch/ATen runtime. */
#ifndef LIE_CUDA_GATHER_PINNED_CUH
#define LIE_CUDA_GATHER_PINNED_CUH
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <type_traits>
#ifdef USE_ROCM
#error This gather preserves the recorded NVIDIA path
#endif
#define C10_WARP_SIZE 32
#define C10_HOST_DEVICE __host__ __device__
#define C10_DEVICE __device__
#define C10_LAUNCH_BOUNDS_2(nt,vt) __launch_bounds__(nt,vt)
#define TORCH_CHECK(cond,...) assert(cond)
#if defined(NDEBUG)
extern "C" {
#if defined(__CUDA_ARCH__) && !(defined(__clang__) && defined(__CUDA__))
__host__ __device__
#endif
void __assert_fail(const char *,const char *,unsigned int,const char *) noexcept __attribute__((__noreturn__));
}
#endif
#define CUDA_KERNEL_ASSERT(cond) \
  if(__builtin_expect(!static_cast<bool>(cond),0)) { \
    __assert_fail(#cond,__FILE__,static_cast<unsigned int>(__LINE__),__func__); \
  }
// Original default NVIDIA nonverbose assertion preserves its full predicate.
#define CUDA_KERNEL_ASSERT_VERBOSE(cond,...) CUDA_KERNEL_ASSERT(cond)
namespace lie_gather_pinned {
namespace at {namespace cuda {namespace detail {
template <typename Value>
struct DivMod {
  Value div, mod;

  C10_HOST_DEVICE DivMod(Value div, Value mod) : div(div), mod(mod) { }
};
template <typename Value>
struct IntDivider {
  IntDivider() = default;
  IntDivider(Value d) : divisor(d) { }

  C10_HOST_DEVICE inline Value div(Value n) const { return n / divisor; }
  C10_HOST_DEVICE inline Value mod(Value n) const { return n % divisor; }
  C10_HOST_DEVICE inline DivMod<Value> divmod(Value n) const {
    return DivMod<Value>(n / divisor, n % divisor);
  }

  Value divisor;
};
template <>
struct IntDivider<unsigned int> {
  static_assert(sizeof(unsigned int) == 4, "Assumes 32-bit unsigned int.");

  IntDivider() = default;

  IntDivider(unsigned int d) : divisor(d) {
    assert(divisor >= 1 && divisor <= INT32_MAX);

    // TODO: gcc/clang has __builtin_clz() but it's not portable.
    for (shift = 0; shift < 32; shift++) if ((1U << shift) >= divisor) break;

    uint64_t one = 1;
    uint64_t magic = ((one << 32) * ((one << shift) - divisor)) / divisor + 1;
    m1 = magic;
    assert(m1 > 0 && m1 == magic);  // m1 must fit in 32 bits.
  }

  C10_HOST_DEVICE inline unsigned int div(unsigned int n) const {
#if defined(__CUDA_ARCH__) || defined(__HIP_DEVICE_COMPILE__)
    // 't' is the higher 32-bits of unsigned 32-bit multiplication of 'n' and
    // 'm1'.
    unsigned int t = __umulhi(n, m1);
    return (t + n) >> shift;
#else
    // Using uint64_t so that the addition does not overflow.
    uint64_t t = ((uint64_t) n * m1) >> 32;
    return (t + n) >> shift;
#endif
  }

  C10_HOST_DEVICE inline unsigned int mod(unsigned int n) const {
    return n - div(n) * divisor;
  }

  C10_HOST_DEVICE inline DivMod<unsigned int> divmod(unsigned int n) const {
    unsigned int q = div(n);
    return DivMod<unsigned int>(q, n - q * divisor);
  }

  unsigned int divisor;  // d above.
  unsigned int m1;  // Magic number: m' above.
  unsigned int shift;  // Shift amounts.
};
}}}
constexpr int MAX_DIMS=25;
template <int NARGS, typename index_t = uint32_t, bool signed_strides = false>
struct OffsetCalculator {
  // We allow having negative strides to implement some operations like torch.flip
  using stride_t = std::conditional_t<signed_strides,
                                      std::make_signed_t<index_t>,
                                      index_t>;
  // The offset for each argument. Wrapper around fixed-size array.
  // On CUDA, zero sized array is not allowed, so when we are handling nullary
  // operators, we need to create a size 1 offset to avoid compiler failure.
  // This size 1 offset is just a placeholder, and we will not use it.
  using offset_type = std::array<stride_t, std::max<int>(NARGS, 1)>;

  // if element_sizes is nullptr, then the strides will be in bytes, otherwise
  // the strides will be in # of elements.
  OffsetCalculator(int dims, const int64_t* sizes, const int64_t* const* strides, const int64_t* element_sizes=nullptr) : dims(dims) {
    TORCH_CHECK(dims <= MAX_DIMS, "tensor has too many (>", MAX_DIMS, ") dims");
    for (int i=0; i < dims; i++){
      sizes_[i] = at::cuda::detail::IntDivider<index_t>(sizes[i]);
      for (int arg = 0; arg < NARGS; arg++) {
        int64_t element_size = (element_sizes == nullptr ? 1LL : element_sizes[arg]);
        strides_[i][arg] = strides[arg][i] / element_size;
      }
    }
  }

  C10_HOST_DEVICE offset_type get(index_t linear_idx) const {
    offset_type offsets;

#if defined(USE_ROCM)
    if ((dims > 0) && (dims <= 2)) {
      auto divmod = sizes_[0].divmod(linear_idx);
#pragma unroll
      for (int arg = 0; arg < NARGS; arg++)
        offsets[arg] = divmod.mod * strides_[0][arg];
      if (dims >= 2) {
        divmod = sizes_[1].divmod(divmod.div);
#pragma unroll
        for (int arg = 0; arg < NARGS; arg++)
          offsets[arg] += divmod.mod * strides_[1][arg];
      }
      // [...]
      return offsets;
    }
#endif

    #pragma unroll
    for (int arg = 0; arg < NARGS; arg++) {
      offsets[arg] = 0;
    }

    #pragma unroll
    for (int dim = 0; dim < MAX_DIMS; ++dim) {
      if (dim == dims) {
        break;
      }
      auto divmod = sizes_[dim].divmod(linear_idx);
      linear_idx = divmod.div;

      #pragma unroll
      for (int arg = 0; arg < NARGS; arg++) {
        offsets[arg] += divmod.mod * strides_[dim][arg];
      }

    }
    return offsets;
  }

  int dims;
  at::cuda::detail::IntDivider<index_t> sizes_[MAX_DIMS];
  stride_t strides_[MAX_DIMS][std::max<int>(NARGS, 1)];
};
constexpr uint32_t num_threads() {
  return C10_WARP_SIZE * 4;
}
constexpr int thread_work_size() { return 8; }
class TensorAssign {
public:
  template <typename scalar_t>
  constexpr C10_DEVICE void operator() (scalar_t* self_data_start, int64_t index, int64_t numel, const scalar_t * src_data) const {
    (void)numel; // suppress unused warning
    *(self_data_start + index) = *src_data;
  }
};
template <int N> struct alignas(N) OpaqueType { char data[N]; };
template <int nt, int vt, typename func_t>
C10_LAUNCH_BOUNDS_2(nt, vt)
__global__ void _scatter_gather_elementwise_kernel(const uint32_t *lie_guard, int N, func_t f) {
  if (*lie_guard) return;

  constexpr int nv = nt * vt;
  int idx = nv * blockIdx.x + threadIdx.x;

  #pragma unroll
  for (int i = 0; i < vt; ++i) {
    if (idx < N) {
      f(idx);
      idx += nt;
    }
  }
}
template<int scalar_bytes>
static cudaError_t launch_original_indexed(const lie_cuda_gather_args *a,const lie_cuda_gather_sizes *z,
                                         int64_t index_size,int64_t index_stride) {
    const int64_t *strides[]={z->strides[0],z->strides[1],z->strides[2]};
    OffsetCalculator<3> offset_calc((int)z->dimensions,z->shape,strides);
    char *self_ptr=(char *)a->output.data,*src_ptr=(char *)a->input.data,*index_ptr=(char *)a->indices.data;
    int64_t numel=(int64_t)z->elements;
    constexpr bool is_scatter_like=false;
    using scalar_t=OpaqueType<scalar_bytes>;
    using index_t=int64_t;
    const TensorAssign f;
auto loop = [=]C10_DEVICE(int i) {
      auto offsets = offset_calc.get(i);

      int64_t idx_dim = *(index_t*)(index_ptr + offsets[2]);
      CUDA_KERNEL_ASSERT_VERBOSE(idx_dim >= 0 && idx_dim < index_size
        && "scatter gather kernel index out of bounds", "Expected 0 <= idx_dim < index_size (%ld), but got idx_dim = %ld", index_size, idx_dim);

      f(
        (scalar_t*)(self_ptr + offsets[0]),
        is_scatter_like ? idx_dim * index_stride : 0,
        numel,
        (scalar_t*)(src_ptr + offsets[1]) + (is_scatter_like ? 0 : idx_dim * index_stride)
      );
    };
    _scatter_gather_elementwise_kernel<num_threads(),thread_work_size()>
        <<<z->grid_x,z->block_threads,0,(cudaStream_t)a->stream>>>(
            (const uint32_t *)a->guard.data,(int)z->elements,loop);
    return cudaGetLastError();
}
template<int scalar_bytes>
static cudaError_t launch_original(const lie_cuda_gather_args *a,const lie_cuda_gather_sizes *z) {
    return launch_original_indexed<scalar_bytes>(a,z,z->source_columns,1);
}
}
#undef CUDA_KERNEL_ASSERT_VERBOSE
#undef CUDA_KERNEL_ASSERT
#undef TORCH_CHECK
#undef C10_LAUNCH_BOUNDS_2
#undef C10_DEVICE
#undef C10_HOST_DEVICE
#undef C10_WARP_SIZE
#endif
