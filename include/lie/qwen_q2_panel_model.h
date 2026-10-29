/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_Q2_PANEL_MODEL_H
#define LIE_QWEN_Q2_PANEL_MODEL_H
#include "lie/qwen_q2_panel_owner.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Private qualification choice,read once when the shared model finishes.
 * The resident-native control pays the same immutable preparation/loan cost
 * as the panel arm while retaining the original numerical consumer. */
typedef enum {
    LIE_QWEN_Q2_PANEL_MODEL_DISABLED = 0,
    LIE_QWEN_Q2_PANEL_MODEL_RESIDENT_NATIVE = 1,
    LIE_QWEN_Q2_PANEL_MODEL_RESIDENT_PANEL = 2,
    LIE_QWEN_Q2_PANEL_MODEL_SHORT_PREFILL = 3
} lie_qwen_q2_panel_model_mode;
lie_qwen_q2_panel_model_mode lie_qwen_q2_panel_model_mode_parse(const char *);
/* A private candidate may qualify automatic short-prefill selection. Existing
 * normal builds pass false. Explicit overrides remain strict and load-once;
 * "1" retains full diagnostic selection, not normal full-context admission. */
lie_qwen_q2_panel_model_mode lie_qwen_q2_panel_model_mode_resolve(
    bool short_prefill_default,const char *);
/* Actual physical frontier includes restored context. Reuses kernel_plan's
 * overflow-safe context contract. Chunk2048 and ordinary prefill are required;
 * the measured short envelope ends at8192. This chooses a consumer only:
 * mirrors/borrowed graph resources retain their existing model lifetime. */
bool lie_qwen_q2_panel_model_context_allowed(lie_qwen_q2_panel_model_mode,
    uint32_t prefix_tokens,uint32_t chunk_tokens,uint32_t context_capacity,
    bool ordinary_prefill);
/* Fresh observations AFTER ordinary weights/executor scratch are allocated.
 * Session bytes are the existing model's full requested-context estimate,not
 * current prefix size. Unknown host memory cannot admit additional mirrors. */
typedef struct {
    uint64_t device_free, host_total, host_available;
    uint64_t session_bytes, deferred_scratch;
    uint32_t layers, sessions;
} lie_qwen_q2_panel_memory;
typedef struct {
    uint64_t mirror_bytes, future_session_bytes, deferred_scratch;
    uint64_t reserve_bytes, available_bytes;
} lie_qwen_q2_panel_budget;
/* Tensor metadata stores K768;the model/consumer uses logical FF640. Keep
 * these arguments distinct. Refuses a swapped/logical-as-stored dimension
 * before allocating or packing;the original physical padding is retained. */
bool lie_qwen_q2_panel_model_source_plan(uint32_t storage_type,size_t m,
    size_t stored_k,size_t logical_k,uint32_t experts,
    lie_qwen_q2_panel_plan *);
/* Explicit complete48-layer allocation,not a timing-fitted layer/context
 * selector. Preserves the existing integrated-host reserve max(4GiB,total/10).
 * Refuses before allocation on unknown observations,overflow or insufficient
 * device/host headroom. No default/performance admission follows from fit. */
lie_status lie_qwen_q2_panel_budget_make(const lie_qwen_q2_panel_memory *,
    lie_qwen_q2_panel_budget *,lie_error *);
/* Exact existing private R551 C ABI. A model binding may reuse its saved
 * object;these declarations neither rebuild nor admit the numerical variant. */
bool lie_qualify_q2_weight_panel_pack(const void *,size_t,void *,size_t,unsigned,void *);
bool lie_qualify_q2_weight_panel(const lie_qwen_routed_request *,
    const lie_qwen_routed_bindings *,const void *,size_t,void *);
#ifdef __cplusplus
}
#endif
#endif
