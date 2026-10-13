/* SPDX-License-Identifier: MIT */
#ifndef LIE_GLM53_QWEN_ROUTED_INTERNAL_H
#define LIE_GLM53_QWEN_ROUTED_INTERNAL_H
#include "qwen_mmq_internal.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Private C17 plan for compact IQ2 paired gate/up and scaled Q2 down.
 * Stored weights remain original. Input uses F16; intermediate stays F32
 * through Flash clamp/SwiGLU and is then power-of-two scaled into F16.
 * Maps are derived from a live MMQ ticket, without a device-count readback. */
typedef struct lie_glm53_routed_plan {
    uint32_t tokens,hidden,ff,experts,slots,assignments,compact_rows;
    uint32_t pair_tile,down_tile,pair_capacity,down_capacity;
    size_t input_bytes,mid_bytes,output_bytes,gate_bytes,down_bytes;
    size_t half_offset,scaled_offset,inverse_offset,bounds_offset;
    size_t token_offset,slot_offset,pair_offset,down_offset,scratch_bytes;
} lie_glm53_routed_plan;
/* One-token AR and two/three-token verification can fold row compaction into
 * bounds preparation; larger batches keep the parallel compaction launch. */
static inline int lie_glm53_routed_short_prep(int enabled,uint32_t tokens) {
    return enabled && tokens>=1u && tokens<=3u;
}
lie_status lie_glm53_routed_plan_make(uint32_t tokens,uint32_t hidden,
    uint32_t ff,uint32_t experts,uint32_t slots,lie_glm53_routed_plan *,lie_error *);
/* Diagnostic only: count the actual live 16-row groups in the device-built
 * padded expert buckets after copying their boundaries to host. Bucket zero
 * is the number of empty experts, buckets 1..8 count executed pair tasks. */
lie_status lie_glm53_routed_live_histogram(const int32_t *padded_bounds,
    uint32_t experts,uint32_t pair_rows,uint64_t histogram[9],
    uint64_t *tasks,lie_error *);
int lie_glm53_qwen_routed_launch(void *stream,const lie_glm53_routed_plan *,
    const lie_glm53_mmq_routes *,const void *maps,const void *gate,
    const void *up,const void *down,const float *input,void *scratch,
    float *mid,float *output);
/* Operator control: original separate Qwen IQ2 projections over a previously
 * prepared compact map. Used to distinguish fusion errors from rounding. */
int lie_glm53_qwen_routed_projections_launch(void *,const lie_glm53_routed_plan *,
    const lie_glm53_mmq_routes *,const void *maps,const void *gate,const void *up,
    const float *input,void *scratch,float *gate_out,float *up_out);
#ifdef __cplusplus
}
#endif
#endif
