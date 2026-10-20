/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_Q8_PLANAR_OWNER_H
#define LIE_QWEN_Q8_PLANAR_OWNER_H
#include "lie/qwen_q8_planar.h"
#include "lie/gpu_resources.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Immutable borrowed binding published only after successful preparation and
 * completion. The existing model resource root owns the mirror. Retire every
 * executor/graph borrower before closing that root; never free this view. */
typedef struct {
    const void *source;
    void *mirror;
    lie_qwen_q8_planar_plan plan;
} lie_qwen_q8_planar_binding;
typedef lie_status (*lie_qwen_q8_planar_enqueue)(void *context,const void *source,
    size_t source_bytes,void *mirror,size_t mirror_bytes,
    const lie_qwen_q8_planar_plan *,void *stream,lie_error *);
/* Model preparation only, not an inference or per-session operation.
 * Unsupported shape/type and insufficient additional budget allocate nothing.
 * Backend failure retains any allocation in resources; out stays unchanged.
 * out must be initially empty. Callback enqueues on the borrowed owner queue. */
lie_status lie_qwen_q8_planar_prepare(lie_gpu_resources *resources,
    const lie_qwen_dense_request *,const void *source,size_t source_bytes,
    size_t additional_budget,lie_qwen_q8_planar_enqueue,void *context,
    lie_qwen_q8_planar_binding *out,lie_error *);
/* ordinary_decode comes from the forward operation, not the numerical head
 * row regime: final prefill logits also use a singleton numerical request. */
bool lie_qwen_q8_planar_binding_matches(const lie_qwen_q8_planar_binding *,
    const void *source,const lie_qwen_dense_request *,bool ordinary_decode);
#ifdef __cplusplus
}
#endif
#endif
