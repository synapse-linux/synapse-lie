// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#include "lie/hip_qwen_attention.h"

// Instantiate the existing ordered attention arithmetic with packetized V.
#define LIE_QWEN_PACKED_DENSE_V_BODY
#include "attention_wmma.hpp"
#undef LIE_QWEN_PACKED_DENSE_V_BODY

namespace lie::qwen_hip::attention {
__global__ void PackDenseValues16Kernel(const uint16_t* source, uint16_t* packed) {
  __shared__ uint16_t tile[16][17];
  const unsigned major = threadIdx.x / 16;
  const unsigned minor = threadIdx.x % 16;
  const unsigned token_start = blockIdx.y * 16;
  const unsigned dim_start = blockIdx.x * 16;
  const unsigned head = blockIdx.z;
  tile[major][minor] = source[(token_start + major) * kWmmaKvWidth +
                             head * kWmmaHeadDim + dim_start + minor];
  __syncthreads();
  packed[((blockIdx.y * kWmmaKvHeads + head) * kWmmaHeadDim + dim_start + major) *
         16 + minor] = tile[minor][major];
}
}

extern "C" bool lie_hip_qwen_attention_packed_v(const lie_qwen_attention_view* view,
    void* scratch, size_t scratch_bytes, void* stream_handle) {
  using namespace lie::qwen_hip::attention;
  lie_qwen_attention_plan plan{};
  if (!lie_qwen_attention_packed_v_plan(view, scratch, scratch_bytes, &plan))
    return false;
  const auto stream = static_cast<hipStream_t>(stream_handle);
  hipLaunchKernelGGL(PackDenseValues16Kernel,
      dim3(16, 128, 2), dim3(256), 0, stream,
      static_cast<const uint16_t*>(view->v), static_cast<uint16_t*>(scratch));
  if (hipGetLastError() != hipSuccess)
    return false;
  hipLaunchKernelGGL((WmmaDensePackedVKernel<16, 16, false, false, kWmmaMaxMaskWords, true>),
      dim3(plan.launch.x, plan.launch.y, plan.launch.z), dim3(plan.launch.threads), 0, stream,
      view->q, view->gate, static_cast<const __half*>(view->k),
      static_cast<const __half*>(scratch), nullptr, 0, view->out, 0, view->rows, 0);
  return hipGetLastError() == hipSuccess;
}
