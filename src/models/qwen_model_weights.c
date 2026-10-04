/* SPDX-License-Identifier: MIT */
/* First-party C17 ownership of the previously qualified Qwen bindings. */
#include "lie/qwen_model_weights.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
struct lie_qwen_model_weights {
    const lie_weight_index *index;lie_qwen_mlx_config config;lie_qwen_model_weight_info info;
    lie_qwen_io_weights *io;lie_qwen_hc_weights *mixer;
    lie_qwen_ple_weights *ple[LIE_QWEN_MLX_PLE_LAYERS];
    lie_qwen_layer_weights layer[LIE_QWEN_MLX_LAYERS];
    lie_qwen_model_weight_group group[1+LIE_QWEN_MLX_LAYERS+LIE_QWEN_MLX_PLE_LAYERS];
    lie_qwen_norm_convention norm;unsigned verified;
};
static lie_status fail(lie_error *e,lie_status s,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return s; }
static uint64_t maximum(uint64_t a,uint64_t b) { return a>b?a:b; }
static int add(uint64_t *out,uint64_t n) { if(n>UINT64_MAX-*out)return 0;*out+=n;return 1; }
static int object(lie_qwen_model_weight_group *g,uint64_t bytes,uint64_t staging) {
    uint64_t padding=(16-(g->packed_bytes%16))%16;
    g->staging_bytes=maximum(g->staging_bytes,staging);
    return add(&g->packed_bytes,padding) && add(&g->packed_bytes,bytes);
}
static int matrix_plan(lie_qwen_model_weight_group *g,lie_affine4_layout raw,lie_affine4_layout packed) {
    uint64_t stage=raw.bytes;return add(&stage,packed.bytes) && object(g,packed.bytes,stage);
}
static int hc_plan(lie_qwen_model_weight_group *g,const lie_qwen_hc_weight_layout *l) {
    return add(&g->payload_bytes,l->payload_bytes) && matrix_plan(g,l->down_raw,l->down_frag) &&
        matrix_plan(g,l->down_raw,l->down_tiled) && matrix_plan(g,l->up_raw,l->up_frag) &&
        matrix_plan(g,l->up_raw,l->up_tiled) && object(g,l->scale_bytes,l->scale_bytes);
}
static lie_status plan(lie_qwen_model_weights *w,lie_error *e) {
    lie_qwen_io_weight_layout io;lie_qwen_hc_weight_layout mix;
    lie_qwen_io_weights_layout(w->io,&io,e);lie_qwen_hc_weights_layout(w->mixer,&mix,e);
    lie_qwen_model_weight_group *g=&w->group[0];
    if(!add(&g->payload_bytes,io.payload_bytes) || !object(g,io.embedding_raw.bytes,io.embedding_raw.bytes) ||
       !matrix_plan(g,io.head_raw,io.head_frag) || !hc_plan(g,&mix))goto overflow;
    w->info=(lie_qwen_model_weight_info){.decoder_layers=w->config.layers,.ple_count=w->config.ple_count,
        .global_payload_bytes=g->payload_bytes,.global_packed_bytes=g->packed_bytes};
    for(unsigned i=0;i<w->config.layers;++i) {
        lie_qwen_layer_weights *l=&w->layer[i];g=&w->group[i+1];
        if(!hc_plan(g,&l->hc_layout[0]) || !hc_plan(g,&l->hc_layout[1]))goto overflow;
        lie_affine4_layout ir,ifr,orr,of;uint64_t params,payload;
        if(l->gdn) { const lie_qwen_gdn_weight_layout *a=&l->gdn_layout;
            ir=a->input_raw;ifr=a->input_frag;orr=a->output_raw;of=a->output_frag;params=a->parameter_bytes;payload=a->payload_bytes;
        } else { const lie_qwen_attn_weight_layout *a=&l->attention_layout;
            ir=a->input_raw;ifr=a->input_frag;orr=a->output_raw;of=a->output_frag;params=a->parameter_bytes;payload=a->payload_bytes;
        }
        if(!add(&g->payload_bytes,payload) || !matrix_plan(g,ir,ifr) || !matrix_plan(g,orr,of) || !object(g,params,params))goto overflow;
        const lie_qwen_moe_weight_layout *m=&l->moe_layout;
        if(m->gate_up_expert_bytes>UINT64_MAX/m->experts || m->down_expert_bytes>UINT64_MAX/m->experts)goto overflow;
        uint64_t gs=m->gate_raw.bytes,ds=m->down_raw.bytes;
        if(!add(&gs,m->gate_up_expert_bytes) || !add(&ds,m->down_expert_bytes) || !add(&g->payload_bytes,m->payload_bytes) ||
           !object(g,(uint64_t)m->gate_up_expert_bytes*m->experts,gs) || !object(g,(uint64_t)m->down_expert_bytes*m->experts,ds) ||
           !object(g,m->router_bytes,maximum(m->router_source_bytes,m->shared_gate_raw.bytes)))goto overflow;
        g->temporary_device_bytes=m->shared_gate_raw.bytes;
        l->payload_bytes=g->payload_bytes;l->packed_bytes=g->packed_bytes;l->staging_bytes=g->staging_bytes;
    }
    for(unsigned i=0;i<w->config.ple_count;++i) {
        lie_qwen_ple_weight_layout p;lie_qwen_ple_weights_layout(w->ple[i],&p,e);g=&w->group[1+w->config.layers+i];
        if(!add(&g->payload_bytes,p.payload_bytes) || !matrix_plan(g,p.key_raw,p.key_frag) ||
           !matrix_plan(g,p.value_raw,p.value_frag) || !object(g,p.parameter_bytes,p.parameter_bytes) ||
           !add(&w->info.hash_constant_bytes,p.metadata_bytes) || !add(&w->info.deferred_table_bytes,p.table_bytes))goto overflow;
    }
    for(unsigned i=0;i<1+w->config.layers+w->config.ple_count;++i) {
        g=&w->group[i];
        if(g->packed_bytes>SIZE_MAX || g->staging_bytes>SIZE_MAX || g->temporary_device_bytes>SIZE_MAX ||
           !add(&w->info.payload_bytes,g->payload_bytes) || !add(&w->info.packed_bytes,g->packed_bytes))goto overflow;
        w->info.staging_bytes=maximum(w->info.staging_bytes,g->staging_bytes);
    }
    return LIE_OK;
overflow:return fail(e,LIE_RESOURCE_LIMIT,"Qwen weight plan overflows addressable storage");
}
void lie_qwen_model_weights_close(lie_qwen_model_weights **out) {
    if(!out || !*out)return;
    lie_qwen_model_weights *w=*out;
    for(unsigned i=0;i<LIE_QWEN_MLX_LAYERS;++i) {
        lie_qwen_layer_weights *l=&w->layer[i];lie_qwen_hc_weights_close(&l->hc[0]);lie_qwen_hc_weights_close(&l->hc[1]);
        lie_qwen_gdn_weights_close(&l->gdn);lie_qwen_attn_weights_close(&l->attention);lie_qwen_moe_weights_close(&l->moe);
    }
    for(unsigned i=0;i<LIE_QWEN_MLX_PLE_LAYERS;++i)lie_qwen_ple_weights_close(&w->ple[i]);
    lie_qwen_io_weights_close(&w->io);lie_qwen_hc_weights_close(&w->mixer);free(w);*out=NULL;
}
lie_status lie_qwen_model_weights_bind(const lie_weight_index *idx,const lie_qwen_mlx_config *c,lie_qwen_model_weights **out,lie_error *e) {
    if(!idx || !c || !out || *out || !c->layers || c->layers>LIE_QWEN_MLX_LAYERS || c->ple_count>LIE_QWEN_MLX_PLE_LAYERS)
        return fail(e,LIE_INVALID,"Invalid Qwen model catalogue request");
    for(unsigned i=0;i<c->layers;++i)if(c->layer_types[i]!=LIE_QWEN_LINEAR && c->layer_types[i]!=LIE_QWEN_ATTENTION)return fail(e,LIE_INVALID,"Invalid Qwen decoder layer kind");
    for(unsigned i=0;i<c->ple_count;++i)if(c->ple_layers[i]>=c->layers || (i && c->ple_layers[i]<=c->ple_layers[i-1]))return fail(e,LIE_INVALID,"PLE layers must be sorted and unique");
    lie_qwen_model_weights *w=calloc(1,sizeof(*w));if(!w)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate Qwen model catalogue");
    w->index=idx;w->config=*c;lie_status s=lie_qwen_io_weights_open(idx,c,&w->io,e);if(s!=LIE_OK)goto error;
    s=lie_qwen_hc_weights_open(idx,c,"language_model.model.hyper_connection_mixer",0,&w->mixer,e);if(s!=LIE_OK)goto error;
    for(unsigned layer=0;layer<c->layers;++layer) {
        lie_qwen_layer_weights *l=&w->layer[layer];char name[192];
        for(unsigned h=0;h<2;++h) {
            snprintf(name,sizeof(name),"language_model.model.layers.%u.%s_hyper_connection",layer,h?"mlp":"attn");
            s=lie_qwen_hc_weights_open(idx,c,name,1,&l->hc[h],e);if(s!=LIE_OK)goto error;
            lie_qwen_hc_weights_layout(l->hc[h],&l->hc_layout[h],e);
        }
        if(c->layer_types[layer]==LIE_QWEN_LINEAR) {
            s=lie_qwen_gdn_weights_open(idx,c,layer,&l->gdn,e);if(s!=LIE_OK)goto error;
            lie_qwen_gdn_weights_layout(l->gdn,&l->gdn_layout,e);
        } else {
            s=lie_qwen_attn_weights_open(idx,c,layer,&l->attention,e);if(s!=LIE_OK)goto error;
            lie_qwen_attn_weights_layout(l->attention,&l->attention_layout,e);
        }
        snprintf(name,sizeof(name),"language_model.model.layers.%u.mlp",layer);s=lie_qwen_moe_weights_open(idx,c,name,&l->moe,e);if(s!=LIE_OK)goto error;
        lie_qwen_moe_weights_layout(l->moe,&l->moe_layout,e);
    }
    for(unsigned i=0;i<c->ple_count;++i) {
        s=lie_qwen_ple_weights_open(idx,c,i,&w->ple[i],e);if(s!=LIE_OK)goto error;
    }
    s=plan(w,e);if(s!=LIE_OK)goto error;
    *out=w;return LIE_OK;
error:lie_qwen_model_weights_close(&w);return s;
}
const lie_qwen_mlx_config *lie_qwen_model_weights_config(const lie_qwen_model_weights *w) { return w?&w->config:NULL; }
const lie_qwen_layer_weights *lie_qwen_model_weights_layer(const lie_qwen_model_weights *w,uint32_t layer) { return w && layer<w->config.layers?&w->layer[layer]:NULL; }
const lie_qwen_io_weights *lie_qwen_model_weights_io(const lie_qwen_model_weights *w) { return w?w->io:NULL; }
const lie_qwen_hc_weights *lie_qwen_model_weights_mixer(const lie_qwen_model_weights *w) { return w?w->mixer:NULL; }
const lie_qwen_ple_weights *lie_qwen_model_weights_ple(const lie_qwen_model_weights *w,uint32_t ordinal) { return w && ordinal<w->config.ple_count?w->ple[ordinal]:NULL; }
lie_status lie_qwen_model_weights_info(const lie_qwen_model_weights *w,lie_qwen_model_weight_info *out,lie_error *e) {
    if(!w || !out)return fail(e,LIE_INVALID,"Invalid Qwen model information request");
    *out=w->info;return LIE_OK;
}
lie_status lie_qwen_model_weights_group(const lie_qwen_model_weights *w,uint32_t group,lie_qwen_model_weight_group *out,lie_error *e) {
    if(!w || !out || group>=1+w->config.layers+w->config.ple_count)return fail(e,LIE_INVALID,"Invalid Qwen weight group");
    *out=w->group[group];return LIE_OK;
}
lie_status lie_qwen_model_weights_verify(lie_qwen_model_weights *w,lie_error *e) {
    if(!w)return fail(e,LIE_INVALID,"Missing Qwen model catalogue");
    w->verified=0;lie_qwen_norm_convention norm;lie_status s=lie_qwen_norm_detect(w->index,&w->config,&norm,e);if(s!=LIE_OK)return s;
    for(unsigned i=0;i<w->config.ple_count;++i) { s=lie_qwen_ple_weights_check(w->ple[i],e);if(s!=LIE_OK)return s; }
    w->norm=norm;w->verified=1;return LIE_OK;
}
lie_status lie_qwen_model_weights_norm(const lie_qwen_model_weights *w,lie_qwen_norm_convention *out,lie_error *e) {
    if(!w || !out || !w->verified)return fail(e,LIE_INVALID,"Qwen model constants have not been verified");
    *out=w->norm;return LIE_OK;
}
