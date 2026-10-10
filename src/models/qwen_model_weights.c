/* SPDX-License-Identifier: MIT */
/* First-party C17 ownership of the previously qualified Qwen bindings. */
#include "lie/qwen_model_weights.h"
#include "lie/qwen_mtp_weights.h"
#include "lie/qwen_draft_weights.h"
#include "qwen_weight_plan.h"
#include "qwen_weight_names.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
struct lie_qwen_model_weights {
    const lie_weight_index *index;lie_qwen_mlx_config config,checkpoint;lie_qwen_model_weight_info info;
    lie_qwen_io_weights *io;lie_qwen_hc_weights *mixer;
    lie_qwen_mtp_weights *mtp;lie_qwen_draft_weights *draft;uint32_t groups;
    lie_qwen_ple_weights *ple[LIE_QWEN_MLX_PLE_LAYERS];
    lie_qwen_layer_weights layer[LIE_QWEN_MLX_LAYERS];
    lie_qwen_model_weight_group group[2+LIE_QWEN_MLX_LAYERS+LIE_QWEN_MLX_PLE_LAYERS];
    lie_qwen_norm_convention norm;unsigned verified;
};
static lie_status fail(lie_error *e,lie_status s,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return s; }
static lie_status plan(lie_qwen_model_weights *w,lie_error *e) {
    lie_qwen_io_weight_layout io;lie_qwen_hc_weight_layout mix;
    lie_qwen_io_weights_layout(w->io,&io,e);lie_qwen_hc_weights_layout(w->mixer,&mix,e);
    lie_qwen_model_weight_group *g=&w->group[0];
    if(!qwp_add(&g->payload_bytes,io.payload_bytes) || !qwp_object(g,io.embedding_raw.bytes,io.embedding_raw.bytes) ||
       !qwp_matrix(g,io.head_raw,io.head_frag) || !qwp_hc(g,&mix))goto overflow;
    w->info=(lie_qwen_model_weight_info){.decoder_layers=w->config.layers,.ple_count=w->config.ple_count,
        .global_payload_bytes=g->payload_bytes,.global_packed_bytes=g->packed_bytes};
    for(unsigned i=0;i<w->config.layers;++i) {
        lie_qwen_layer_weights *l=&w->layer[i];g=&w->group[i+1];
        if(!qwp_layer(g,l))goto overflow;
    }
    for(unsigned i=0;i<w->config.ple_count;++i) {
        lie_qwen_ple_weight_layout p;lie_qwen_ple_weights_layout(w->ple[i],&p,e);g=&w->group[1+w->config.layers+i];
        if(!qwp_add(&g->payload_bytes,p.payload_bytes) || !qwp_matrix(g,p.key_raw,p.key_frag) ||
           !qwp_matrix(g,p.value_raw,p.value_frag) || !qwp_object(g,p.parameter_bytes,p.parameter_bytes) ||
           !qwp_add(&w->info.hash_constant_bytes,p.metadata_bytes) || !qwp_add(&w->info.deferred_table_bytes,p.table_bytes))goto overflow;
    }
    if(w->mtp) {
        lie_qwen_mtp_weight_view m;lie_status s=lie_qwen_mtp_weights_view(w->mtp,&m,e);if(s!=LIE_OK)return s;
        g=&w->group[w->groups-1];
        if(w->draft) {
            lie_qwen_draft_weight_view d;s=lie_qwen_draft_weights_view(w->draft,&d,e);if(s!=LIE_OK)return s;
            if(!qwp_add(&g->payload_bytes,d.raw.bytes) || !qwp_object(g,d.fragment.bytes,d.staging_bytes) ||
               !qwp_object(g,d.ids_bytes,d.ids_bytes))goto overflow;
        }
        if(!qwp_add(&g->payload_bytes,m.group.payload_bytes) || !qwp_object(g,m.group.packed_bytes,m.group.staging_bytes))goto overflow;
        g->temporary_device_bytes=m.group.temporary_device_bytes;
    }
    for(unsigned i=0;i<w->groups;++i) {
        g=&w->group[i];
        if(g->packed_bytes>SIZE_MAX || g->staging_bytes>SIZE_MAX || g->temporary_device_bytes>SIZE_MAX ||
           !qwp_add(&w->info.payload_bytes,g->payload_bytes) || !qwp_add(&w->info.packed_bytes,g->packed_bytes))goto overflow;
        w->info.staging_bytes=qwp_max(w->info.staging_bytes,g->staging_bytes);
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
    lie_qwen_mtp_weights_close(&w->mtp);lie_qwen_draft_weights_close(&w->draft);
    lie_qwen_io_weights_close(&w->io);lie_qwen_hc_weights_close(&w->mixer);free(w);*out=NULL;
}
lie_status lie_qwen_model_weights_bind(const lie_weight_index *idx,const lie_qwen_mlx_config *c,lie_qwen_model_weights **out,lie_error *e) {
    return lie_qwen_model_weights_bind_selected(idx,c,NULL,out,e);
}
lie_status lie_qwen_model_weights_bind_selected(const lie_weight_index *idx,const lie_qwen_mlx_config *c,const lie_qwen_draft_selection *selected,lie_qwen_model_weights **out,lie_error *e) {
    return lie_qwen_model_weights_bind_load(idx,c,1,selected,out,e);
}
lie_status lie_qwen_model_weights_bind_load(const lie_weight_index *idx,const lie_qwen_mlx_config *checkpoint,uint32_t load_mtp,const lie_qwen_draft_selection *selected,lie_qwen_model_weights **out,lie_error *e) {
    if(!idx || !checkpoint || !out || *out || load_mtp>1 || !checkpoint->layers || checkpoint->layers>LIE_QWEN_MLX_LAYERS || checkpoint->ple_count>LIE_QWEN_MLX_PLE_LAYERS || checkpoint->mtp_layers>1)
        return fail(e,LIE_INVALID,"Invalid Qwen model catalogue request");
    if(checkpoint->quant_kind!=LIE_QWEN_QUANT_MLX)
        return fail(e,LIE_UNSUPPORTED,"ModelOpt weight and forward dispatch is not converted yet");
    lie_qwen_mlx_config loaded=*checkpoint;if(!load_mtp)loaded.mtp_layers=0;
    const lie_qwen_mlx_config *c=&loaded;
    for(unsigned i=0;i<c->layers;++i)if(c->layer_types[i]!=LIE_QWEN_LINEAR && c->layer_types[i]!=LIE_QWEN_ATTENTION)return fail(e,LIE_INVALID,"Invalid Qwen decoder layer kind");
    for(unsigned i=0;i<c->ple_count;++i)if(c->ple_layers[i]>=c->layers || (i && c->ple_layers[i]<=c->ple_layers[i-1]))return fail(e,LIE_INVALID,"PLE layers must be sorted and unique");
    lie_qwen_model_weights *w=calloc(1,sizeof(*w));if(!w)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate Qwen model catalogue");
    w->index=idx;w->config=*c;w->checkpoint=*checkpoint;w->groups=1+c->layers+c->ple_count+(c->mtp_layers!=0);
    lie_qwen_weight_names names=lie_qwen_weight_names_select(idx);
    lie_status s=lie_qwen_io_weights_open(idx,c,&w->io,e);if(s!=LIE_OK)goto error;
    char mixer[LIE_WEIGHT_NAME_LIMIT+1];snprintf(mixer,sizeof(mixer),"%shyper_connection_mixer",names.model);
    s=lie_qwen_hc_weights_open(idx,c,mixer,0,&w->mixer,e);if(s!=LIE_OK)goto error;
    for(unsigned layer=0;layer<c->layers;++layer) {
        lie_qwen_layer_weights *l=&w->layer[layer];char name[192];
        for(unsigned h=0;h<2;++h) {
            snprintf(name,sizeof(name),"%slayers.%u.%s_hyper_connection",names.model,layer,h?"mlp":"attn");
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
        snprintf(name,sizeof(name),"%slayers.%u.mlp",names.model,layer);s=lie_qwen_moe_weights_open(idx,c,name,&l->moe,e);if(s!=LIE_OK)goto error;
        lie_qwen_moe_weights_layout(l->moe,&l->moe_layout,e);
    }
    for(unsigned i=0;i<c->ple_count;++i) {
        s=lie_qwen_ple_weights_open(idx,c,i,&w->ple[i],e);if(s!=LIE_OK)goto error;
    }
    if(c->mtp_layers) {
        s=selected?lie_qwen_draft_weights_open_selected(w->io,selected,&w->draft,e):lie_qwen_draft_weights_open(w->io,&w->draft,e);if(s!=LIE_OK)goto error;
        s=lie_qwen_mtp_weights_open(idx,c,&w->mtp,e);if(s!=LIE_OK)goto error;
    }
    s=plan(w,e);if(s!=LIE_OK)goto error;
    *out=w;return LIE_OK;
error:lie_qwen_model_weights_close(&w);return s;
}
const lie_qwen_mlx_config *lie_qwen_model_weights_config(const lie_qwen_model_weights *w) { return w?&w->config:NULL; }
const lie_qwen_mlx_config *lie_qwen_model_weights_checkpoint_config(const lie_qwen_model_weights *w) { return w?&w->checkpoint:NULL; }
const lie_weight_index *lie_qwen_model_weights_index(const lie_qwen_model_weights *w) { return w?w->index:NULL; }
const lie_qwen_layer_weights *lie_qwen_model_weights_layer(const lie_qwen_model_weights *w,uint32_t layer) { return w && layer<w->config.layers?&w->layer[layer]:NULL; }
const lie_qwen_io_weights *lie_qwen_model_weights_io(const lie_qwen_model_weights *w) { return w?w->io:NULL; }
const lie_qwen_hc_weights *lie_qwen_model_weights_mixer(const lie_qwen_model_weights *w) { return w?w->mixer:NULL; }
const lie_qwen_ple_weights *lie_qwen_model_weights_ple(const lie_qwen_model_weights *w,uint32_t ordinal) { return w && ordinal<w->config.ple_count?w->ple[ordinal]:NULL; }
lie_status lie_qwen_model_weights_check_ple_views(const lie_qwen_model_weights *w,uint32_t ordinal,
    const lie_qwen_ple_constant_views *views,lie_error *e) {
    if(!w || ordinal>=w->config.ple_count)return fail(e,LIE_INVALID,"Invalid original PLE constant check ordinal");
    return lie_qwen_ple_weights_check_views(w->ple[ordinal],views,e);
}
const lie_qwen_mtp_weights *lie_qwen_model_weights_mtp(const lie_qwen_model_weights *w) { return w?w->mtp:NULL; }
void lie_qwen_model_weights_uncheck_ple(const lie_qwen_model_weights *w,uint32_t ordinal) {
    if(w && ordinal<w->config.ple_count)lie_qwen_ple_weights_uncheck(w->ple[ordinal]);
}
const lie_qwen_draft_weights *lie_qwen_model_weights_draft(const lie_qwen_model_weights *w) { return w?w->draft:NULL; }
uint32_t lie_qwen_model_weights_groups(const lie_qwen_model_weights *w) { return w?w->groups:0; }
lie_status lie_qwen_model_weights_info(const lie_qwen_model_weights *w,lie_qwen_model_weight_info *out,lie_error *e) {
    if(!w || !out)return fail(e,LIE_INVALID,"Invalid Qwen model information request");
    *out=w->info;return LIE_OK;
}
lie_status lie_qwen_model_weights_group(const lie_qwen_model_weights *w,uint32_t group,lie_qwen_model_weight_group *out,lie_error *e) {
    if(!w || !out || group>=w->groups)return fail(e,LIE_INVALID,"Invalid Qwen weight group");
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
void lie_qwen_model_weights_revoke(lie_qwen_model_weights *w) {
    if(!w)return;
    w->verified=0;memset(&w->norm,0,sizeof(w->norm));
    for(uint32_t i=0;i<w->config.ple_count;++i)lie_qwen_ple_weights_uncheck(w->ple[i]);
}
lie_status lie_qwen_model_weights_accept_gpu_norm(lie_qwen_model_weights *w,const lie_qwen_norm_convention *norm,lie_error *e) {
    if(!w || !norm)return fail(e,LIE_INVALID,"Missing native Qwen calibration owner or result");
    w->verified=0;uint64_t payload=0;
    for(uint32_t i=0;i<w->config.layers;++i) {
        uint64_t bytes=w->layer[i].hc_layout[0].scale_bytes/2;
        if(!qwp_add(&payload,bytes))return fail(e,LIE_RESOURCE_LIMIT,"Native Qwen calibration payload overflows");
    }
    if((norm->mode!=LIE_QWEN_NORM_SCALE && norm->mode!=LIE_QWEN_NORM_DELTA) ||
       norm->layers!=w->config.layers || norm->payload_bytes!=payload)
        return fail(e,LIE_INVALID,"Native Qwen calibration differs from bound norm geometry");
    for(uint32_t i=0;i<w->config.ple_count;++i)if(!lie_qwen_ple_weights_checked(w->ple[i]))
        return fail(e,LIE_INVALID,"Native Qwen PLE constants have not been checked");
    w->norm=*norm;w->verified=1;return LIE_OK;
}
