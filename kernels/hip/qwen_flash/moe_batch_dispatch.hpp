// SPDX-License-Identifier: MIT
#pragma once
#include "lie/qwen_moe_vector.h"

// Keep wave64 launches in the translation unit built for that wave size.
namespace lie::qwen_hip::moe_vector {
void launch_q4_all_groups(const lie_qwen_moe_vector_shape &, const lie_qwen_moe_vector_step &,
                          const void *gate, const void *up, const void *input,
                          const int32_t *groups, float *out, void *stream);
}
