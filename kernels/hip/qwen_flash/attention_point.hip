// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#include "lie/qwen_point_attention.h"
#include "attention_scalar_head_triple.hpp"

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1150__)
#error "The Point UD first-block binding requires gfx1150"
#endif

// A zero-start dense Point plan needs no sparse mask, compact key
// arrays or cross-wave key publication. Keep the three-head F32 order.
namespace lie::qwen_hip::attention {
__launch_bounds__(256) __global__ void AttentionPointDenseFullTiles(
    const float* q, const __half* k_cache, const __half* v_cache, float* out,
    const std::uint32_t* start_pos) {
#define LIE_QWEN_ATTENTION_GROUP_DENSE_IMPLICIT 1
#define LIE_QWEN_ATTENTION_GROUP_READLANE 1
#define LIE_QWEN_ATTENTION_GROUP_HEAD_FINALIZE 1
#define LIE_QWEN_ATTENTION_GROUP_FULL_TILES 1
#include "attention_scalar_head_triple_body.inc"
#undef LIE_QWEN_ATTENTION_GROUP_FULL_TILES
#undef LIE_QWEN_ATTENTION_GROUP_HEAD_FINALIZE
#undef LIE_QWEN_ATTENTION_GROUP_READLANE
#undef LIE_QWEN_ATTENTION_GROUP_DENSE_IMPLICIT
}
}

extern "C" bool lie_hip_qwen_point_f32(const lie_qwen_attention_plan *plan,
    const float *query, const void *keys, const void *values, float *output,
    const uint32_t *position, void *stream) {
  if (!plan || !query || !keys || !values || !output || !position || plan->sparse ||
      plan->heads_per_block != 3 || plan->launch.x != 8 || plan->launch.y != 2048 ||
      plan->launch.z != 1 || plan->launch.threads != 256)
    return false;
  using namespace lie::qwen_hip::attention;
  hipLaunchKernelGGL(AttentionPointDenseFullTiles, dim3(plan->launch.x, plan->launch.y),
      dim3(plan->launch.threads), 0, static_cast<hipStream_t>(stream),
      query, static_cast<const __half*>(keys), static_cast<const __half*>(values),
      output, position);
  return true;
}
