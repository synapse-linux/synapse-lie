/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_POINT_ATTENTION_H
#define LIE_QWEN_POINT_ATTENTION_H
#include "lie/gguf.h"
#include "lie/qwen_attention_model.h"

#ifdef __cplusplus
extern "C" {
#endif

/* Point UD first-block contract. The original C17 planner owns the launch
 * geometry. Neither a partial restore nor a later dense block is eligible. */
static inline bool lie_qwen_point_f32_plan(const lie_qwen_attention_model_request *r,
        uint32_t gate, uint32_t up, uint32_t down, lie_qwen_attention_plan *out) {
    if (!r || r->start_pos || r->context_capacity != 4096 || r->scratch_rows != 2048 ||
        r->sparse || gate != up || (gate != LIE_GGUF_Q4_K && gate != LIE_GGUF_Q5_K) ||
        (down != LIE_GGUF_Q5_1 && down != LIE_GGUF_Q8_0))
        return false;
    return lie_qwen_attention_f32_prefill_plan(r, true, out);
}

bool lie_hip_qwen_point_f32(const lie_qwen_attention_plan *plan, const float *query,
    const void *keys, const void *values, float *output, const uint32_t *position,
    void *stream);

#ifdef __cplusplus
}
#endif
#endif
