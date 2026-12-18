// SPDX-License-Identifier: MIT
#include "lie/hip_qwen_moe_vector.h"
#include "moe_batch_wave64.hpp"
#include "moe_batch_dispatch.hpp"
namespace {
using namespace lie::qwen_hip::moe_vector;
}
#if LIE_QWEN_Q4_GATE_ONE_GFX1151
void lie::qwen_hip::moe_vector::launch_q4_all_groups(
    const lie_qwen_moe_vector_shape &s, const lie_qwen_moe_vector_step &step,
    const void *gate, const void *up, const void *input, const int32_t *groups, float *out,
    void *opaque) {
    const dim3 grid(step.grid.x, step.grid.y, step.grid.z), block(step.block_x, step.block_y);
    hipLaunchKernelGGL((mul_mat_vec_moe_batch<false, true>), grid, block, 0,
                       static_cast<hipStream_t>(opaque), gate, up,
                       static_cast<const block_q8_1 *>(input), groups, out, int(s.k),
                       int(s.m), int(s.used), int(s.input_stride));
}
#endif
extern "C" bool lie_hip_qwen_moe_batch_wave64(const void *gate, const void *up, const void *input,
                                              const int32_t *groups, float *out, uint32_t k,
                                              uint32_t rows, uint32_t used, uint32_t stride,
                                              void *opaque) {
    lie_qwen_moe_vector_plan p;
    if (!gate || !up || !input || !groups || !out ||
        !lie_qwen_moe_batch_wave64_plan_make(k, rows, used, stride, &p))
        return false;
    auto stream = static_cast<hipStream_t>(opaque);
    for (uint32_t i = 0; i < p.count; ++i) {
        const auto &step = p.steps[i];
        const dim3 grid(step.grid.x, step.grid.y, step.grid.z), block(step.block_x, step.block_y);
        if (step.operation == LIE_QWEN_MOE_BATCH_WAVE64) {
            hipLaunchKernelGGL((mul_mat_vec_moe_batch<false>), grid, block, 0, stream, gate, up,
                               static_cast<const block_q8_1 *>(input), groups, out, int(k),
                               int(rows), int(used), int(stride));
        } else {
            hipLaunchKernelGGL((mul_mat_vec_moe_batch<true>), grid, block, 0, stream, gate, up,
                               static_cast<const block_q8_1 *>(input), groups, out, int(k),
                               int(rows), int(used), int(stride));
        }
    }
    return true;
}
