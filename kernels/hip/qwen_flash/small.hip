// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Algorithm-preserving port from the selected independently fetched Gufo source.
// No numerical tuning or changed launch geometry. See third_party/gufo-NOTICE.
#include "lie/hip_qwen_small.h"
#include "scalar.hpp"
#include <hip/hip_runtime.h>
#include <stdexcept>
namespace lie::qwen_hip::small {
enum class WeightType : std::uint32_t { kF32=0,kF16=1,kQ8_0=8,kBF16=30 };
using scalar::RowBytes;
using scalar::RowElement;
using scalar::WaveSum;
namespace {
/// One wave per weight row, kSmallGemmRows rows per block: the row is read
/// once (four consecutive elements per lane per step) while up to eight
/// tokens accumulate in registers, then a wave reduction per token.
constexpr unsigned kSmallGemmRows = 4;
template<WeightType type, unsigned tokens, bool grouped = false>
__global__ void SmallGemmKernel(const void* w, const float* x, float* out,
                                std::uint32_t m, std::uint32_t k) {
  if constexpr (grouped) {
    x += std::size_t{blockIdx.y} * tokens * k;
    out += std::size_t{blockIdx.y} * tokens * m;
  }
  const std::uint32_t lane = threadIdx.x % warpSize;
  const std::uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (row >= m) {
    return;
  }
  const auto* wrow =
      static_cast<const std::uint8_t*>(w) + RowBytes(type, k) * row;
  float acc[tokens] = {};
  for (std::uint32_t i0 = lane * 4; i0 < k; i0 += warpSize * 4) {
    float wv[4];
#pragma unroll
    for (unsigned r = 0; r < 4; ++r) {
      wv[r] = i0 + r < k ? RowElement(wrow, type, i0 + r) : 0.0f;
    }
#pragma unroll
    for (unsigned j = 0; j < tokens; ++j) {
      const float* xr = x + static_cast<std::size_t>(j) * k + i0;
      float dot = 0.0f;
#pragma unroll
      for (unsigned r = 0; r < 4; ++r) {
        dot += wv[r] * (i0 + r < k ? xr[r] : 0.0f);
      }
      acc[j] += dot;
    }
  }
#pragma unroll
  for (unsigned j = 0; j < tokens; ++j) {
    const float total = WaveSum(acc[j]);
    if (lane == 0) {
      out[static_cast<std::size_t>(j) * m + row] = total;
    }
  }
}

// Original F16 HC up weights: one wave per output row, with aligned
// eight-byte weight and sixteen-byte activation loads. The last 64 values
// occupy only lanes 0..15. Preserve the generic dot and wave reduction.
__global__ void HcUpF16VecKernel(const __half* w, const float* x, float* out) {
  constexpr unsigned k = 320;
  const unsigned lane = threadIdx.x % warpSize;
  const unsigned row = blockIdx.x * 4 + threadIdx.x / warpSize;
  const __half* wrow = w + std::size_t(row) * k;
  float acc = 0.0f;
#pragma unroll
  for (unsigned step = 0; step < 3; ++step) {
    if (step == 2 && lane >= 16) {
      continue;
    }
    const unsigned i = step * 128 + lane * 4;
    const uint2 packed = *reinterpret_cast<const uint2*>(wrow + i);
    const float4 value = *reinterpret_cast<const float4*>(x + i);
    const __half2 lo = __builtin_bit_cast(__half2, packed.x);
    const __half2 hi = __builtin_bit_cast(__half2, packed.y);
    // The measured generic F16 scalar ISA folds the four products directly
    // into one accumulator in component order 0, 1, 2, 3. Keep that RN tree
    // across all three groups despite fast-math vector-load scheduling.
    acc = __fmaf_rn(__half2float(__low2half(lo)), value.x, acc);
    acc = __fmaf_rn(__half2float(__high2half(lo)), value.y, acc);
    acc = __fmaf_rn(__half2float(__low2half(hi)), value.z, acc);
    acc = __fmaf_rn(__half2float(__high2half(hi)), value.w, acc);
  }
  const float total = WaveSum(acc);
  if (lane == 0) {
    out[row] = total;
  }
}

// Original F16 HC down weights, 16 waves cooperating on each long row.
// FP32 products/accumulation and a small shared reduction; no weight
// conversion.
__global__ void HcDownF16VecKernel(const __half* w, const float* x,
                                   float* out) {
  constexpr unsigned k = 10240;
  constexpr unsigned waves = 16;
  const unsigned row = blockIdx.x;
  const unsigned lane = threadIdx.x % 32;
  const unsigned wave = threadIdx.x / 32;
  const __half* wrow = w + std::size_t(row) * k;
  float acc = 0.0f;
  for (unsigned i = threadIdx.x * 4; i < k; i += waves * 32 * 4) {
    float dot = 0.0f;
#pragma unroll
    for (unsigned j = 0; j < 4; ++j) {
      dot += __half2float(wrow[i + j]) * x[i + j];
    }
    acc += dot;
  }
  __shared__ float partial[waves];
  const float reduced = WaveSum(acc);
  if (lane == 0) {
    partial[wave] = reduced;
  }
  __syncthreads();
  if (wave == 0) {
    const float total = WaveSum(lane < waves ? partial[lane] : 0.0f);
    if (lane == 0) {
      out[row] = total;
    }
  }
}

} // private kernels
template<WeightType type, unsigned tokens>
void LaunchSmallGemm(const void* w, const float* x, float* out, std::uint32_t m,
                     std::uint32_t k, hipStream_t stream) {
  hipLaunchKernelGGL((SmallGemmKernel<type, tokens>),
                     dim3((m + kSmallGemmRows - 1) / kSmallGemmRows),
                     dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
}

template<WeightType type>
void SmallGemmForType(const void* w, const float* x, float* out,
                      std::uint32_t tokens, std::uint32_t m, std::uint32_t k,
                      hipStream_t stream) {
  if (tokens > 8) {
    const auto groups = tokens / 8;
    hipLaunchKernelGGL((SmallGemmKernel<type, 8, true>),
                       dim3((m + kSmallGemmRows - 1) / kSmallGemmRows, groups),
                       dim3(kSmallGemmRows * 32), 0, stream, w, x, out, m, k);
    const auto consumed = groups * 8;
    x += std::size_t{consumed} * k;
    out += std::size_t{consumed} * m;
    tokens -= consumed;
    if (tokens == 0)
      return;
  }
  switch (tokens) {
    case 1:
      return LaunchSmallGemm<type, 1>(w, x, out, m, k, stream);
    case 2:
      return LaunchSmallGemm<type, 2>(w, x, out, m, k, stream);
    case 3:
      return LaunchSmallGemm<type, 3>(w, x, out, m, k, stream);
    case 4:
      return LaunchSmallGemm<type, 4>(w, x, out, m, k, stream);
    case 5:
      return LaunchSmallGemm<type, 5>(w, x, out, m, k, stream);
    case 6:
      return LaunchSmallGemm<type, 6>(w, x, out, m, k, stream);
    case 7:
      return LaunchSmallGemm<type, 7>(w, x, out, m, k, stream);
    case 8:
      return LaunchSmallGemm<type, 8>(w, x, out, m, k, stream);
    default:
      throw std::logic_error("small projection requires 1-8 token rows");
  }
}

void SmallGemm(const void* w, WeightType type, const float* x, float* out,
               std::uint32_t n_tokens, std::uint32_t m, std::uint32_t k,
               hipStream_t stream) {
  if (type == WeightType::kF16 && n_tokens == 1 && m == 10240 && k == 320) {
    hipLaunchKernelGGL(HcUpF16VecKernel, dim3(10240 / 4), dim3(128), 0, stream,
                       static_cast<const __half*>(w), x, out);
    return;
  }
  if (type == WeightType::kF16 && n_tokens == 1 && m == 320 && k == 10240) {
    hipLaunchKernelGGL(HcDownF16VecKernel, dim3(320), dim3(512), 0, stream,
                       static_cast<const __half*>(w), x, out);
    return;
  }
  switch (type) {
    case WeightType::kF32:
      return SmallGemmForType<WeightType::kF32>(w, x, out, n_tokens, m, k,
                                                stream);
    case WeightType::kBF16:
      return SmallGemmForType<WeightType::kBF16>(w, x, out, n_tokens, m, k,
                                                 stream);
    case WeightType::kF16:
      return SmallGemmForType<WeightType::kF16>(w, x, out, n_tokens, m, k,
                                                stream);
    default:
      throw std::logic_error("unsupported small projection format");
  }
}

}
extern "C" bool lie_hip_qwen_small_gemm(const void *w,uint32_t type,
    const float *x,float *out,uint32_t rows,uint32_t m,uint32_t k,void *stream) {
    if(!w||!x||!out||!rows||!m||!k||(type!=0&&type!=1&&type!=30))return false;
    lie::qwen_hip::small::SmallGemm(w,static_cast<lie::qwen_hip::small::WeightType>(type),
        x,out,rows,m,k,static_cast<hipStream_t>(stream));
    return true;
}
