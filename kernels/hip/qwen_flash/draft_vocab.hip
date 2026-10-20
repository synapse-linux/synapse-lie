// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse C ABI adaptation.
// Exact kernel bodies from gufo-org/gufo a38917ab986c57f17c97b512f9ed985935f9116d,
// src/models/qwen38_flash_next/kernels/rocm/kernels.hip.cpp.
// See third_party/gufo-LICENSE and third_party/gufo-NOTICE.
#include "lie/hip_mtp_vocab.h"
#include "lie/qwen_mtp_vocab.h"
#include <hip/hip_runtime.h>
#include <cmath>
#include <cstdint>

namespace lie::qwen_hip::draft_vocab {
__global__ void MaskDraftLogitsKernel(float* logits, const std::int32_t* table,
                                      std::uint32_t n) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && table[i] < 0)
    logits[i] = -INFINITY;
}
__global__ void GatherDraftLogitsKernel(float* logits,
                                        const std::int32_t* table,
                                        std::uint32_t prefix, std::uint32_t n) {
  // One block: every read finishes before any write, so the table rows can
  // overwrite the logits they are gathered from.
  const std::uint32_t i = threadIdx.x;
  float value = -INFINITY;
  if (i < n && table[i] >= 0)
    value = logits[table[i]];
  __syncthreads();
  if (i < n)
    logits[prefix + i] = value;
}
__global__ void RemapDraftIdsKernel(std::uint32_t* ids, std::uint32_t n,
                                    std::uint32_t prefix,
                                    const std::int32_t* table) {
  const std::uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n && ids[i] >= prefix)
    ids[i] = static_cast<std::uint32_t>(table[ids[i] - prefix]);
}
}

extern "C" bool lie_hip_mtp_vocab_mask(float *logits, const int32_t *table,
    uint32_t slots, void *opaque) {
    if (!logits || !table || !slots || slots > LIE_QWEN_MTP_DRAFT_TABLE) return false;
    hipLaunchKernelGGL(lie::qwen_hip::draft_vocab::MaskDraftLogitsKernel,
        dim3((slots + 255u) / 256u), dim3(256), 0,
        static_cast<hipStream_t>(opaque), logits, table, slots);
    return true;
}
extern "C" bool lie_hip_mtp_vocab_gather(float *logits, const int32_t *table,
    uint32_t prefix, uint32_t slots, void *opaque) {
    if (!logits || !table || !prefix || !slots || slots > LIE_QWEN_MTP_DRAFT_TABLE ||
        prefix > UINT32_MAX - slots) return false;
    hipLaunchKernelGGL(lie::qwen_hip::draft_vocab::GatherDraftLogitsKernel,
        dim3(1), dim3(slots), 0, static_cast<hipStream_t>(opaque),
        logits, table, prefix, slots);
    return true;
}
extern "C" bool lie_hip_mtp_vocab_remap(uint32_t *ids, uint32_t count,
    uint32_t prefix, const int32_t *table, void *opaque) {
    if (!ids || !table || !prefix || !count || count > LIE_QWEN_MTP_DRAFT_TABLE) return false;
    hipLaunchKernelGGL(lie::qwen_hip::draft_vocab::RemapDraftIdsKernel,
        dim3((count + 255u) / 256u), dim3(256), 0,
        static_cast<hipStream_t>(opaque), ids, count, prefix, table);
    return true;
}
