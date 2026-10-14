/* SPDX-License-Identifier: MIT */
#ifndef LIE_GLM53_SESSION_INTERNAL_H
#define LIE_GLM53_SESSION_INTERNAL_H
#include "lie/glm53_session.h"
#include "lie/kernel_plan.h"
#include "matrix_plan.h"

/* Host launcher routes, not GPU kernel IDs. Matrix variants retain their
 * matrix_plan.h IDs; 16..31 identify dynamic host launcher routes. */
enum {
    GLM53_LAUNCH_BATCH_Q8_RECON=16,
    GLM53_LAUNCH_BATCH_Q8_DENSE=17,
    GLM53_LAUNCH_BATCH_QWEN_MMQ=18,
    GLM53_LAUNCH_BATCH_BF16_MATRIX=19,
    GLM53_LAUNCH_BATCH_BF16_DIRECT=20,
    GLM53_LAUNCH_BATCH_ROUTER_MATRIX=21,
    GLM53_LAUNCH_BATCH_ROUTER_DIRECT=22,
    GLM53_LAUNCH_BATCH_Q8_PAIR=23,
    GLM53_LAUNCH_BATCH_MMQ_PAIR=24,
    GLM53_LAUNCH_BATCH_HEADS=25,
    GLM53_LAUNCH_DECODE_HEADS=26,
    GLM53_LAUNCH_DECODE_EXPERTS=27,
    GLM53_LAUNCH_KDA_LOWRANK_GROUP=28,
    GLM53_LAUNCH_HC_FUSED_PREFILL=29,
    GLM53_LAUNCH_KDA_QK_HALF=30,
    GLM53_LAUNCH_KDA_V_HALF=31
};
typedef struct {
    lie_kernel_plan_info *plan; /* Same owner as the admitted model. */
    uint16_t entry[2][LIE_GLM53_ROLE_COUNT];
    uint16_t kda_qkv_group;
} lie_glm53_dispatch_observer;
static inline void lie_glm53_dispatch_observe(lie_glm53_dispatch_observer *observer,
    unsigned phase,lie_glm53_role role,unsigned route) {
    if(!observer || !observer->plan || phase>1 || role>=LIE_GLM53_ROLE_COUNT ||
       route>=64)return;
    uint16_t index=observer->entry[phase][role];
    if(index>=observer->plan->count)return;
    lie_kernel_plan_entry *entry=&observer->plan->entries[index];
    if(entry->dispatch_count<UINT64_MAX)++entry->dispatch_count;
    entry->observed_route_mask|=UINT64_C(1)<<route;
}
static inline void lie_glm53_dispatch_observe_kda_group(
    lie_glm53_dispatch_observer *observer) {
    if(!observer || !observer->plan || observer->kda_qkv_group>=observer->plan->count)
        return;
    lie_kernel_plan_entry *entry=&observer->plan->entries[observer->kda_qkv_group];
    if(entry->dispatch_count<UINT64_MAX)++entry->dispatch_count;
    entry->observed_route_mask|=UINT64_C(1)<<GLM53_MATRIX_KDA_QKV_GROUP;
}

/* The provider owns this catalog for the model lifetime. Sessions copy its
 * admitted choices, so the reported kernel plan and numerical dispatch agree.
 * Standalone session callers continue to resolve their own catalog. */
lie_status lie_glm53_session_open_resolved(const lie_glm53_model *model,
    const lie_glm53_matrix_catalog *catalog,
    lie_glm53_dispatch_observer *observer,uint32_t context_tokens,
    uint32_t prefill_chunk_tokens,bool mtp,lie_glm53_session **out,lie_error *e);
#endif
