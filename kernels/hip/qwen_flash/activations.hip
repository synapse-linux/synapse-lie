// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
// Preserved selected numerical bodies and launch geometry; see provenance.
#include "lie/hip_qwen_activations.h"
#include "scalar.hpp"
#include <hip/hip_bfloat16.h>
#include <hip/hip_runtime.h>
#include <limits>
namespace lie::qwen_hip::activations {
using scalar::kThreads;
using scalar::Blocks;
using scalar::SigmoidF;
using scalar::SiluF;
namespace {
__global__ void WidenHalfKernel(const __half* input, float* output,
                                std::size_t count) {
  const std::size_t i = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
  if (i < count)
    output[i] = __half2float(input[i]);
}

__global__ void SiluScaleKernel(float* x, float scale, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    x[i] = SiluF(x[i] * scale);
  }
}

__global__ void SwigluHalfKernel(const float* __restrict__ gate,
                                 const float* __restrict__ up,
                                 __half* __restrict__ out, std::size_t count) {
  const std::size_t i =
      (blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x) * 4;
  if (i + 4 > count) {
    for (std::size_t j = i; j < count; ++j) {
      out[j] = __float2half(SiluF(gate[j]) * up[j]);
    }
    return;
  }
  const float4 g = *reinterpret_cast<const float4*>(gate + i);
  const float4 u = *reinterpret_cast<const float4*>(up + i);
  const __half2 lo = __floats2half2_rn(SiluF(g.x) * u.x, SiluF(g.y) * u.y);
  const __half2 hi = __floats2half2_rn(SiluF(g.z) * u.z, SiluF(g.w) * u.w);
  *reinterpret_cast<__half2*>(out + i) = lo;
  *reinterpret_cast<__half2*>(out + i + 2) = hi;
}

__global__ void SwigluKernel(float* gate, const float* up, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    gate[i] = SiluF(gate[i]) * up[i];
  }
}

__global__ void SigmoidMulKernel(float* x, const float* g, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    x[i] *= SigmoidF(g[i]);
  }
}

template<typename T>
__global__ void NarrowKernel(const float* x, T* out, std::size_t count) {
  const std::size_t i =
      blockIdx.x * static_cast<std::size_t>(blockDim.x) + threadIdx.x;
  if (i < count) {
    out[i] = T(x[i]);
  }
}
}
void SiluScale(float* x, float scale, std::size_t count, hipStream_t stream) {
  hipLaunchKernelGGL(SiluScaleKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, x, scale, count);
}

void Swiglu(float* gate, const float* up, std::size_t count,
            hipStream_t stream) {
  hipLaunchKernelGGL(SwigluKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, gate, up, count);
}

void SwigluHalf(const float* gate, const float* up, __half* out,
                std::size_t count, hipStream_t stream) {
  hipLaunchKernelGGL(SwigluHalfKernel, dim3(Blocks((count + 3) / 4)),
                     dim3(kThreads), 0, stream, gate, up, out, count);
}

void SigmoidMul(float* x, const float* g, std::size_t count,
                hipStream_t stream) {
  hipLaunchKernelGGL(SigmoidMulKernel, dim3(Blocks(count)), dim3(kThreads), 0,
                     stream, x, g, count);
}

void WidenHalf(const __half* input, float* output, std::size_t count,
               hipStream_t stream) {
  if (count != 0)
    hipLaunchKernelGGL(WidenHalfKernel, dim3((count + 255) / 256), dim3(256), 0,
                       stream, input, output, count);
}

void NarrowActivations(const float* x, void* out, bool bf16, std::size_t count,
                       hipStream_t stream) {
  if (bf16) {
    hipLaunchKernelGGL(NarrowKernel<hip_bfloat16>, dim3(Blocks(count)),
                       dim3(kThreads), 0, stream, x,
                       static_cast<hip_bfloat16*>(out), count);
  } else {
    hipLaunchKernelGGL(NarrowKernel<__half>, dim3(Blocks(count)),
                       dim3(kThreads), 0, stream, x, static_cast<__half*>(out),
                       count);
  }
}
}

namespace {
bool valid_count(std::size_t count) noexcept {
  return count > 0 && count <= std::size_t{std::numeric_limits<unsigned>::max()} * 256;
}
}
extern "C" bool lie_hip_qwen_narrow(const float* x,void* out,std::uint32_t type,
    std::size_t count,void* stream) {
  if (!x || !out || !valid_count(count) || (type != 1 && type != 30)) return false;
  lie::qwen_hip::activations::NarrowActivations(x,out,type==30,count,static_cast<hipStream_t>(stream));
  return true;
}
extern "C" bool lie_hip_qwen_widen_half(const void* x,float* out,std::size_t count,void* stream) {
  if (!count) return true;
  if (!x || !out || !valid_count(count)) return false;
  lie::qwen_hip::activations::WidenHalf(static_cast<const __half*>(x),out,count,static_cast<hipStream_t>(stream));
  return true;
}
extern "C" bool lie_hip_qwen_silu_scale(float* x,float scale,std::size_t count,void* stream) {
  if (!x || !valid_count(count)) return false;
  lie::qwen_hip::activations::SiluScale(x,scale,count,static_cast<hipStream_t>(stream));
  return true;
}
extern "C" bool lie_hip_qwen_swiglu(float* gate,const float* up,std::size_t count,void* stream) {
  if (!gate || !up || !valid_count(count)) return false;
  lie::qwen_hip::activations::Swiglu(gate,up,count,static_cast<hipStream_t>(stream));
  return true;
}
extern "C" bool lie_hip_qwen_swiglu_half(const float* gate,const float* up,void* out,
    std::size_t count,void* stream) {
  if (!gate || !up || !out || !valid_count(count)) return false;
  lie::qwen_hip::activations::SwigluHalf(gate,up,static_cast<__half*>(out),count,static_cast<hipStream_t>(stream));
  return true;
}
extern "C" bool lie_hip_qwen_sigmoid_mul(float* x,const float* gate,std::size_t count,void* stream) {
  if (!x || !gate || !valid_count(count)) return false;
  lie::qwen_hip::activations::SigmoidMul(x,gate,count,static_cast<hipStream_t>(stream));
  return true;
}
