/* SPDX-License-Identifier: MIT */
/* Shared loading-arena accounting for original main and MTP layer bindings. */
#ifndef LIE_QWEN_WEIGHT_PLAN_INTERNAL_H
#define LIE_QWEN_WEIGHT_PLAN_INTERNAL_H
#include "lie/qwen_model_weights.h"
static inline uint64_t qwp_max(uint64_t a,uint64_t b) { return a>b?a:b; }
static inline int qwp_add(uint64_t *out,uint64_t n) { if(n>UINT64_MAX-*out)return 0;*out+=n;return 1; }
static inline int qwp_object(lie_qwen_model_weight_group *g,uint64_t bytes,uint64_t staging) {
    uint64_t padding=(16-(g->packed_bytes%16))%16;
    g->staging_bytes=qwp_max(g->staging_bytes,staging);
    return qwp_add(&g->packed_bytes,padding) && qwp_add(&g->packed_bytes,bytes);
}
static inline int qwp_matrix(lie_qwen_model_weight_group *g,lie_affine4_layout raw,lie_affine4_layout packed) {
    uint64_t stage=raw.bytes;return qwp_add(&stage,packed.bytes) && qwp_object(g,packed.bytes,stage);
}
static inline int qwp_hc(lie_qwen_model_weight_group *g,const lie_qwen_hc_weight_layout *l) {
    return qwp_add(&g->payload_bytes,l->payload_bytes) && qwp_matrix(g,l->down_raw,l->down_frag) &&
        qwp_matrix(g,l->down_raw,l->down_tiled) && qwp_matrix(g,l->up_raw,l->up_frag) &&
        qwp_matrix(g,l->up_raw,l->up_tiled) && qwp_object(g,l->scale_bytes,l->scale_bytes);
}
static inline int qwp_layer(lie_qwen_model_weight_group *g,lie_qwen_layer_weights *l) {
    if(!qwp_hc(g,&l->hc_layout[0]) || !qwp_hc(g,&l->hc_layout[1]))return 0;
    lie_affine4_layout ir,ifr,orr,of;uint64_t params,payload;
    if(l->gdn) { const lie_qwen_gdn_weight_layout *a=&l->gdn_layout;
        ir=a->input_raw;ifr=a->input_frag;orr=a->output_raw;of=a->output_frag;params=a->parameter_bytes;payload=a->payload_bytes;
    } else { const lie_qwen_attn_weight_layout *a=&l->attention_layout;
        ir=a->input_raw;ifr=a->input_frag;orr=a->output_raw;of=a->output_frag;params=a->parameter_bytes;payload=a->payload_bytes;
    }
    if(!qwp_add(&g->payload_bytes,payload) || !qwp_matrix(g,ir,ifr) || !qwp_matrix(g,orr,of) || !qwp_object(g,params,params))return 0;
    const lie_qwen_moe_weight_layout *m=&l->moe_layout;
    if(!m->experts || m->gate_up_expert_bytes>UINT64_MAX/m->experts || m->down_expert_bytes>UINT64_MAX/m->experts)return 0;
    uint64_t gs=m->gate_raw.bytes,ds=m->down_raw.bytes;
    if(!qwp_add(&gs,m->gate_up_expert_bytes) || !qwp_add(&ds,m->down_expert_bytes) || !qwp_add(&g->payload_bytes,m->payload_bytes) ||
       !qwp_object(g,(uint64_t)m->gate_up_expert_bytes*m->experts,gs) || !qwp_object(g,(uint64_t)m->down_expert_bytes*m->experts,ds) ||
       !qwp_object(g,m->router_bytes,qwp_max(m->router_source_bytes,m->shared_gate_raw.bytes)))return 0;
    g->temporary_device_bytes=m->shared_gate_raw.bytes;
    l->payload_bytes=g->payload_bytes;l->packed_bytes=g->packed_bytes;l->staging_bytes=g->staging_bytes;
    return 1;
}
#endif
