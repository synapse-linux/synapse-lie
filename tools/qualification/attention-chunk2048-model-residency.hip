// SPDX-License-Identifier: MIT
// Reuse the exact selected host-only handle-address bridge with distinct names.
#include "attention-chunk2048-model.h"
#define lie_hip_qwen_attention_tagged_resident lie_hip_qwen_attention_chunk2048_resident
#define lie_attn_qk_tagged_early_handle lie_attn_chunk2048_early_handle
#define lie_attn_qk_tagged_late_handle lie_attn_chunk2048_late_handle
#include "../../kernels/hip/qwen_flash/attention_tagged_residency.hip"
