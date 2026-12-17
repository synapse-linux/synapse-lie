// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Gufo contributors; Synapse adaptations.
#include "lie/qwen_point_attention.h"
#include "attention_scalar_head_triple.hpp"

#if defined(__HIP_DEVICE_COMPILE__) && !defined(__gfx1150__)
#error "The Point UD first-block binding requires gfx1150"
#endif

extern "C" bool lie_hip_qwen_point_f32(const lie_qwen_attention_plan *plan,
    const float *query, const void *keys, const void *values, float *output,
    const uint32_t *position, void *stream) {
  if (!plan || !query || !keys || !values || !output || !position || plan->sparse ||
      plan->heads_per_block != 3 || plan->launch.x != 8 || plan->launch.y != 2048 ||
      plan->launch.z != 1 || plan->launch.threads != 256)
    return false;
  using namespace lie::qwen_hip::attention;
  hipLaunchKernelGGL(AttentionScalarHeadTriple, dim3(plan->launch.x, plan->launch.y),
      dim3(plan->launch.threads), 0, static_cast<hipStream_t>(stream),
      query, static_cast<const __half*>(keys), static_cast<const __half*>(values),
      nullptr, 0, output, position);
  return true;
}
