/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_HC_Q8_NORM_VIEW_H
#define LIE_QWEN_HC_Q8_NORM_VIEW_H
#include "lie/qwen_hc.h"
#include "lie/qwen_stage.h"
#include "lie/gguf.h"
#include "lie/kernel_plan.h"
/* Complete borrowed producer/down/mix contract on one ordered GPU stream.
 * Pointer/extent validation does not enqueue, allocate or select a model path.
 * Eligibility and the one-use handoff below belong to the shared C17 owner. */
enum {
    LIE_QWEN_HQV_RES, LIE_QWEN_HQV_BLOCK, LIE_QWEN_HQV_INJECT, LIE_QWEN_HQV_GAMMA, LIE_QWEN_HQV_NEXT_W,
    LIE_QWEN_HQV_NORMAL, LIE_QWEN_HQV_NORM_HALF, LIE_QWEN_HQV_SCALES, LIE_QWEN_HQV_NEXT,
    LIE_QWEN_HQV_DOWN_W, LIE_QWEN_HQV_UP_W, LIE_QWEN_HQV_LOW, LIE_QWEN_HQV_LOW_HALF,
    LIE_QWEN_HQV_MIX, LIE_QWEN_HQV_MIX_HALF, LIE_QWEN_HQV_Q8, LIE_QWEN_HQV_COUNT
};
typedef struct { void *data; size_t bytes; } lie_qwen_hqv_span;
typedef struct { uint32_t rows; lie_qwen_hqv_span span[LIE_QWEN_HQV_COUNT]; } lie_qwen_hqv_binding;
static inline bool lie_qwen_hqv_valid(const lie_qwen_hqv_binding *b) {
    if (!b || b->rows < 96 || b->rows > 2049) return false;
    const size_t n = b->rows;
    lie_qwen_q8_stage_plan q;
    if (!lie_qwen_q8_stage_plan_make(n, 2560, &q)) return false;
    const size_t need[LIE_QWEN_HQV_COUNT] = {
        n*10240*4, n*2560*4, n*12*4, 10240*4, 4*10240*4,
        n*10240*4, n*10240*2, n*4*4, n*12*4,
        320*10240*2, 10240*320*2, n*320*4, n*320*2,
        n*2560*4, n*2560*2, q.bytes
    };
    for (unsigned i = 0; i < LIE_QWEN_HQV_COUNT; ++i) {
        uintptr_t p = (uintptr_t)b->span[i].data;
        if (!p || p%16 || b->span[i].bytes < need[i] || p > UINTPTR_MAX-need[i])
            return false;
        for (unsigned j = 0; j < i; ++j) {
            uintptr_t r = (uintptr_t)b->span[j].data;
            /* The existing producer consumes all injection inputs before its
             * barriers and final publication. Exact in-place next injection
             * is a qualified model contract; partial overlap is never valid. */
            if (p==r && ((i==LIE_QWEN_HQV_NEXT && j==LIE_QWEN_HQV_INJECT) ||
                         (i==LIE_QWEN_HQV_MIX_HALF && j==LIE_QWEN_HQV_NORM_HALF)))
                continue; /* Down has retired its reads before mix rewrites half. */
            if (p < r+need[j] && r < p+need[i]) return false;
        }
    }
    return true;
}
/* One stack-scoped adjacent handoff. It is consumed on success AND mismatch.
 * The explicit half-ready predicate must come from the existing stage owner;
 * pointer equality alone never permits reading an omitted F32 buffer. */
typedef struct { lie_qwen_hqv_binding binding; bool live,failed; } lie_qwen_hqv_ticket;
static inline void lie_qwen_hqv_clear(lie_qwen_hqv_ticket *t) {
    if (!t) return;
#ifdef __cplusplus
    *t = {};
#else
    *t = (lie_qwen_hqv_ticket){0};
#endif
}
static inline void lie_qwen_hqv_fail(lie_qwen_hqv_ticket *t) {
    lie_qwen_hqv_clear(t); if (t) t->failed=true;
}
/* The build supplies qualification for its device/profile. A diagnostic may
 * disable that admitted default, never opt an unqualified device in. Normal
 * callers pass NULL and do not consult the process environment. */
static inline bool lie_qwen_hqv_enabled(bool qualified_target,
                                       const char *diagnostic_override) {
    return qualified_target && !(diagnostic_override &&
        diagnostic_override[0]=='0' && diagnostic_override[1]=='\0');
}
/* R352/R355/R357 qualify the exact producer and its complete 2K..256K model
 * envelope. Normal builds supply the target/profile default; internal exact
 * overrides follow the same C17 policy as other admitted numerical variants.
 * This never substitutes for phase, context or borrowed-span eligibility. */
static inline bool lie_qwen_hqv_register_even_enabled(
        bool qualified_default,const char *diagnostic_override) {
    return lie_kernel_variant_enabled(qualified_default,diagnostic_override);
}
static inline bool lie_qwen_hqv_register_even_context_allowed(
        uint32_t prefix,uint32_t rows,uint32_t capacity) {
    const lie_kernel_context_scope scope={2048,262144};
    return rows==2048 && lie_kernel_context_allowed(&scope,prefix,rows,capacity);
}
/* Model envelope only. Architecture/profile enablement is supplied
 * by the caller, never inferred merely from ISA legality or row capacity. */
static inline bool lie_qwen_hqv_model_eligible(
        const lie_qwen_hc_projection_request *r,bool ordinary_prefill,
        bool tracing,bool steering) {
    lie_qwen_hc_projection_route route;
    return r&&ordinary_prefill&&!tracing&&!steering&&r->rows==2048&&
        r->matrix_rows&&!r->exact_verify_pair&&r->hc_dim==10240&&
        r->max_half_cols>=r->hc_dim&&
        r->inject_output&&r->has_inject&&r->inject.storage_type==LIE_GGUF_F32&&
        r->inject.rows==4&&r->inject.cols==10240&&
        lie_qwen_hc_projection_route_make(r,&route)&&route.fused_raw_projection;
}
static inline bool lie_qwen_hqv_publish(lie_qwen_hqv_ticket *t,
        const lie_qwen_hqv_binding *b) {
    lie_qwen_hqv_clear(t);
    if (!t || !lie_qwen_hqv_valid(b) || b->rows!=2048) return false;
    t->binding=*b; t->live=true; return true;
}
static inline bool lie_qwen_hqv_take(lie_qwen_hqv_ticket *t,
        const lie_qwen_hqv_binding *expected,bool eligible,bool half_ready) {
    if (!t) return false;
    bool match=t->live&&!t->failed&&eligible&&half_ready&&expected&&expected->rows==2048&&
        lie_qwen_hqv_valid(expected)&&t->binding.rows==expected->rows;
    if (match) for (unsigned i=0;i<LIE_QWEN_HQV_COUNT;++i) {
        if (t->binding.span[i].data!=expected->span[i].data ||
            t->binding.span[i].bytes!=expected->span[i].bytes) match=false;
    }
    lie_qwen_hqv_clear(t); return match;
}
#endif
