// SPDX-License-Identifier: MIT
#pragma once
#include "moe_layout.hpp"

namespace lie::qwen_hip::moe_vector {

hipError_t q2_down_direct_probe(const block_q2_K*, const block_q8_1*, const int32_t*,
                               float*, unsigned, hipStream_t);

hipError_t q2_down_dot_probe(const block_q2_K*, const block_q8_1*, const int32_t*,
                              float*, unsigned, unsigned, hipStream_t);

} // namespace lie::qwen_hip::moe_vector
