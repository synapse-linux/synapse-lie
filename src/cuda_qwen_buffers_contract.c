/* SPDX-License-Identifier: MIT */
/* Constructor geometry follows the complete TensorFold v0.6.1 state.py,
 * attention.py, cuda/moe.py and cuda/experts.py at the recorded official pin.
 * Copyright (c) 2026 TensorFold contributors; third_party/TensorFold-LICENSE.
 * Independent C17 allocation contracts; no numerical CPU model forward. */
#include "cuda_qwen_buffers_internal.h"
#include <stdio.h>
static lie_status bad(lie_error *e,const char *s) { if(e)snprintf(e->message,sizeof(e->message),"%s",s);return LIE_INVALID; }
static const char *const names[LIE_QWB_COUNT]={
    "ids","ids_host","last","last_host","h","pss","normed","xs_normed","dn","dn_mix","act","xs_act","inj_a","inj_m","up","mixed","xs_mixed","branch",
    "pa","q","iq","attn.po","attn.pm","attn.pl","attn.out","attn.ids","attn.nk","attn.sparse","attn.scores","gated","xs_gated",
    "moe.logits","moe.pick","moe.wts","moe.plan.members","moe.plan.items","moe.plan.counts","moe.plan.rank","moe.plan.hist","moe.act","moe.y",
    "proj","windows","sid","conv_ptr","pos_blk","gout","gxs","attn_o","streams","logits",
    "part_branch","part_moe","g_branch","g_moe","cand","cand_all",
    "ple_w","ple_s","ple_b","ple_hw","ple_hs","ple_hb","ple_v","ple_hv","ple_emb","xs_ple","ple_keys","ple_vals","ple_gated","ple_pss","ple_nrow","part",
    "mtp_e","mtp_xe","mtp_eo","mtp_hn","mtp_xh","mtp_hs","mtp_in"};
const char *lie_cuda_qwen_buffer_name(uint32_t id) { return id<LIE_QWB_COUNT?names[id]:NULL; }
static int put(lie_cuda_qwen_buffers_layout *l,uint32_t id,uint32_t type,uint32_t pin,uint32_t init,const uint64_t *dims,uint32_t rank) {
    static const uint32_t width[]={0,4,8,2,4,2};
    if(id>=LIE_QWB_COUNT || type<1 || type>5 || !rank || rank>4)return 0;
    lie_cuda_qwen_buffer_tensor *s=&l->tensors[id];s->rank=rank;s->dtype=type;s->pinned=pin;s->initialization=init;
    uint64_t n=width[type];
    for(uint32_t i=0;i<rank;++i) { if(dims[i]>UINT32_MAX || (dims[i] && n>SIZE_MAX/dims[i]))return 0;s->shape[i]=(uint32_t)dims[i];n*=dims[i]; }
    s->bytes=n;s->allocation_bytes=n+(id==LIE_QWB_MOE_COUNTS?4:0);
    uint64_t *total=pin?&l->pinned_bytes:&l->device_allocation_bytes;
    if(s->allocation_bytes>SIZE_MAX || *total>UINT64_MAX-s->allocation_bytes)return 0;
    *total+=s->allocation_bytes;
    if(!pin) { if(l->device_tensor_bytes>UINT64_MAX-n)return 0;l->device_tensor_bytes+=n; }
    return 1;
}
lie_status lie_cuda_qwen_buffers_plan(const lie_qwen_mlx_config *c,const lie_cuda_qwen_buffers_options *o,lie_cuda_qwen_buffers_layout *out,lie_error *e) {
    if(!c || !o || !out || o->abi_version!=1 || o->struct_bytes!=sizeof(*o) || !o->rows || o->rows>65535 ||
       !o->capacity || o->capacity>INT32_MAX || o->prefill>1 || o->moe_prefill>2 || !o->world || o->world>256 ||
       !o->head_vocab || o->head_vocab>1048576 || !c->hidden || c->hidden>65536 || c->hidden%256 ||
       !c->hc_streams || c->hc_streams>8 || (c->hc_streams&(c->hc_streams-1)) || !c->hc_lowrank || c->hc_lowrank>4096 || c->hc_lowrank%32 ||
       !c->layers || c->layers>LIE_QWEN_MLX_LAYERS || !c->heads || c->heads>1024 || !c->kv_heads || c->kv_heads>1024 ||
       !c->head_dim || c->head_dim>1024 || c->head_dim%32 || !c->index_heads || c->index_heads>1024 ||
       !c->index_dim || c->index_dim>65536 || !c->index_budget || c->index_budget>1048576 || !c->index_ratio || c->index_ratio>1024 ||
       !c->key_heads || c->key_heads>1024 || !c->value_heads || c->value_heads>1024 || c->key_dim!=128 || c->value_dim!=128 ||
       !c->conv_kernel || c->conv_kernel>32 || !c->experts || c->experts>=1024 || !c->top_k || c->top_k>c->experts ||
       !c->moe_width || c->moe_width>65536 || !c->ngram_heads || c->ngram_heads>1024 || !c->ple_dim ||
       c->ple_dim>65536 || c->ple_dim%(2*c->ngram_heads) || (c->ple_dim/(2*c->ngram_heads))%32)
        return bad(e,"Invalid original Qwen buffer geometry or ABI");
    lie_cuda_qwen_buffers_layout l={.options=*o,.hidden=c->hidden,.streams=c->hc_streams,.low=c->hc_lowrank,.width=c->moe_width,
        .slots=c->top_k+1,.experts=c->experts+1,.metadata_bytes=sizeof(lie_cuda_qwen_buffers)};
    l.options.moe_prefill=o->moe_prefill==2?o->prefill:o->moe_prefill;l.moe_tile=l.options.moe_prefill?64:16;
    for(uint32_t i=0;i<c->layers;++i) { if(c->layer_types[i]==LIE_QWEN_LINEAR)++l.linear_layers;else if(c->layer_types[i]!=LIE_QWEN_ATTENTION)return bad(e,"Invalid original Qwen buffer layer kind"); }
    uint64_t r=o->rows,d=c->hidden,s=c->hc_streams,wide=d*s,low=c->hc_lowrank,head_rows=o->prefill?16:r;
    uint64_t ar=o->prefill && r>256?256:r,keys=(uint64_t)c->index_budget+c->index_ratio-1;
    if(keys>o->capacity)keys=o->capacity;
    uint64_t nch=(keys+511)/512,nb=((uint64_t)o->capacity+c->index_ratio-1)/c->index_ratio;
    l.attention_rows=(uint32_t)ar;l.attention_chunks=(uint32_t)nch;
    uint64_t pairs=r*l.slots,items=(pairs<l.experts?pairs:l.experts)+pairs/16;
    uint64_t pw=(2ull*c->key_heads+2ull*c->value_heads)*128+2ull*c->value_heads;
    l.projection_width=(uint32_t)pw;
    uint64_t nrow=r*2*c->ngram_heads,dh=c->ple_dim/(2*c->ngram_heads);
#define T(id,type,pin,init,...) do { const uint64_t dims_[]={__VA_ARGS__};if(!put(&l,LIE_QWB_##id,LIE_QWB_##type,pin,LIE_QWB_##init,dims_,sizeof(dims_)/sizeof(*dims_)))return bad(e,"Original Qwen buffer size overflow"); } while(0)
    T(IDS,I32,0,ZERO,r);T(IDS_HOST,I32,1,ZERO,r);T(LAST,I32,0,ZERO,r);T(LAST_HOST,I32,1,ZERO,r);
    T(H,BF16,0,EMPTY,r,wide);T(PSS,F32,0,EMPTY,r,d/256,s);T(NORMED,BF16,0,EMPTY,r,wide);T(XS_NORMED,F32,0,EMPTY,r,wide/32);
    T(DN,BF16,0,EMPTY,r,low+s);T(DN_MIX,BF16,0,EMPTY,r,low);T(ACT,BF16,0,EMPTY,r,low);T(XS_ACT,F32,0,EMPTY,r,low/32);
    T(INJ_A,BF16,0,EMPTY,r,s);T(INJ_M,BF16,0,EMPTY,r,s);T(UP,BF16,0,EMPTY,r,wide);T(MIXED,BF16,0,EMPTY,r,d);T(XS_MIXED,F32,0,EMPTY,r,d/32);T(BRANCH,BF16,0,EMPTY,r,d);
    T(PA,BF16,0,EMPTY,r,2ull*c->heads*c->head_dim+2ull*c->kv_heads*c->head_dim+((uint64_t)c->index_heads+1)*c->index_dim);
    T(Q,BF16,0,EMPTY,r,c->heads,c->head_dim);T(IQ,BF16,0,EMPTY,r,c->index_heads,c->index_dim);
    T(ATTN_PO,F32,0,ZERO,ar,nch,c->heads,c->head_dim);T(ATTN_PM,F32,0,ZERO,ar,nch,c->heads);T(ATTN_PL,F32,0,ZERO,ar,nch,c->heads);
    T(ATTN_OUT,BF16,0,EMPTY,ar,c->heads,c->head_dim);T(ATTN_IDS,I32,0,ZERO,ar,(uint64_t)c->index_budget+c->index_ratio);
    T(ATTN_NK,I32,0,ZERO,ar);T(ATTN_SPARSE,I32,0,ZERO,ar);if(o->capacity>c->index_budget)T(ATTN_SCORES,F32,0,ZERO,ar,nb);
    T(GATED,BF16,0,EMPTY,r,(uint64_t)c->heads*c->head_dim);T(XS_GATED,F32,0,EMPTY,r,(uint64_t)c->heads*c->head_dim/32);
    T(MOE_LOGITS,F32,0,EMPTY,r,l.experts);T(MOE_PICK,I32,0,EMPTY,r,l.slots);T(MOE_WTS,F32,0,EMPTY,r,l.slots);
    T(MOE_MEMBERS,I32,0,ZERO,pairs);T(MOE_ITEMS,I32,0,ZERO,items,3);T(MOE_COUNTS,I32,0,ZERO,2);
    T(MOE_RANK,I32,0,ZERO,pairs>1024?pairs:1);T(MOE_HIST,I32,0,ZERO,pairs>1024?(pairs+1023)/1024*l.experts:1);
    T(MOE_ACT,BF16,0,EMPTY,r,l.slots,c->moe_width);T(MOE_Y,BF16,0,EMPTY,r,l.slots,d);
    if(!l.options.moe_prefill) { l.device_tensor_bytes-=l.tensors[LIE_QWB_MOE_Y].bytes;l.device_allocation_bytes-=l.tensors[LIE_QWB_MOE_Y].allocation_bytes;
        T(MOE_Y,F32,0,EMPTY,r,l.slots,d); }
    T(PROJ,BF16,0,ZERO,o->prefill?1:l.linear_layers,r,pw);
    if(o->prefill) { T(WINDOWS,I32,0,WINDOW_INDICES,r,c->conv_kernel);T(SID,I32,0,ZERO,r);T(CONV_PTR,I64,0,ZERO,1);T(POS_BLK,I32,0,ZERO,1); }
    T(GOUT,BF16,0,EMPTY,r,(uint64_t)c->value_heads*128);T(GXS,F32,0,EMPTY,r,(uint64_t)c->value_heads*128/32);
    T(ATTN_O,BF16,0,EMPTY,r,c->heads,c->head_dim);T(STREAMS,BF16,0,EMPTY,r,wide);T(LOGITS,BF16,0,EMPTY,head_rows,o->head_vocab);
    if(o->world>1) { T(PART_BRANCH,F32,0,EMPTY,r,d);T(PART_MOE,F32,0,EMPTY,r,d);T(G_BRANCH,F32,0,EMPTY,(uint64_t)o->world*r*d);T(G_MOE,F32,0,EMPTY,(uint64_t)o->world*r*d);
        T(CAND,F32,0,EMPTY,head_rows,65);T(CAND_ALL,F32,0,EMPTY,(uint64_t)o->world*head_rows*65); }
    T(PLE_W,I32,0,ZERO,nrow,dh/8);T(PLE_S,BF16,0,ZERO,nrow,dh/32);T(PLE_B,BF16,0,ZERO,nrow,dh/32);
    T(PLE_HW,I32,1,ZERO,nrow,dh/8);T(PLE_HS,I16,1,ZERO,nrow,dh/32);T(PLE_HB,I16,1,ZERO,nrow,dh/32);
    T(PLE_V,BF16,0,ZERO,nrow,dh);T(PLE_HV,BF16,1,ZERO,nrow,dh);
    T(PLE_EMB,BF16,0,EMPTY,r,c->ple_dim);T(XS_PLE,F32,0,EMPTY,r,c->ple_dim/32);T(PLE_KEYS,BF16,0,EMPTY,r,wide);
    T(PLE_VALS,BF16,0,EMPTY,r,d);T(PLE_GATED,BF16,0,EMPTY,r,wide);T(PLE_PSS,F32,0,EMPTY,r,s);T(PLE_NROW,BF16,0,EMPTY,r,wide);
    T(PART,F32,0,EMPTY,o->prefill?1:32*(r>4?r:4)*2560);
    T(MTP_E,BF16,0,EMPTY,r,d);T(MTP_XE,F32,0,EMPTY,r,d/32);T(MTP_EO,BF16,0,EMPTY,r,d);T(MTP_HN,BF16,0,EMPTY,r,wide);
    T(MTP_XH,F32,0,EMPTY,r,wide/32);T(MTP_HS,BF16,0,EMPTY,r*s,d);T(MTP_IN,BF16,0,EMPTY,r,wide);
#undef T
    if(l.device_allocation_bytes>o->device_budget_bytes || l.pinned_bytes>o->pinned_budget_bytes || l.metadata_bytes>o->metadata_budget_bytes) {
        if(e)snprintf(e->message,sizeof(e->message),"Original Qwen buffers exceed admitted resource budgets");
        return LIE_RESOURCE_LIMIT;
    }
    *out=l;return LIE_OK;
}
static int view(const lie_cuda_qwen_buffers_view *v) { return v && v->layout && v->stream && v->layout->options.abi_version==1; }
lie_status lie_cuda_qwen_buffers_hc_bind(const lie_cuda_qwen_buffers_view *v,uint32_t mlp,lie_cuda_hc_args *a,lie_error *e) {
    if(!view(v) || !a || mlp>1 || !a->rows || a->rows>v->layout->options.rows || a->dims!=v->layout->hidden || a->streams!=v->layout->streams ||
       a->low!=v->layout->low || a->prefill!=v->layout->options.prefill || a->stream!=v->stream)return bad(e,"HC does not match original buffer window");
    lie_cuda_hc_args b=*a;const lie_cuda_span *p=v->tensors;
    b.buffers[LIE_HC_H]=p[LIE_QWB_H];b.buffers[LIE_HC_PSS]=p[LIE_QWB_PSS];b.buffers[LIE_HC_NORMED]=p[LIE_QWB_NORMED];b.buffers[LIE_HC_NORM_SUMS]=p[LIE_QWB_XS_NORMED];
    b.buffers[LIE_HC_DOWN]=p[b.prefill?(b.has_inject?LIE_QWB_DN:LIE_QWB_DN_MIX):LIE_QWB_PART];
    b.buffers[LIE_HC_ACT]=p[LIE_QWB_ACT];b.buffers[LIE_HC_ACT_SUMS]=p[LIE_QWB_XS_ACT];b.buffers[LIE_HC_INJECT]=b.has_inject?p[mlp?LIE_QWB_INJ_M:LIE_QWB_INJ_A]:(lie_cuda_span){0};
    b.buffers[LIE_HC_UP]=p[LIE_QWB_UP];b.buffers[LIE_HC_MIXED]=p[LIE_QWB_MIXED];b.buffers[LIE_HC_MIX_SUMS]=p[LIE_QWB_XS_MIXED];
    if(b.weight_layout==LIE_HC_WEIGHT_TILED)b.buffers[LIE_HC_NORM_SUMS]=b.buffers[LIE_HC_UP]=(lie_cuda_span){0};
    lie_cuda_hc_sizes z;lie_status r=lie_cuda_hc_validate(&b,&z,e);if(r==LIE_OK)*a=b;return r;
}
lie_status lie_cuda_qwen_buffers_moe_bind(const lie_cuda_qwen_buffers_view *v,lie_cuda_moe_args *a,lie_error *e) {
    if(!view(v) || !a || !a->plan.rows || a->plan.rows>v->layout->options.rows || a->dims!=v->layout->hidden || a->width!=v->layout->width ||
       a->input_stride!=a->dims || a->plan.slots!=v->layout->slots || a->plan.experts!=v->layout->experts ||
       a->plan.prefill!=v->layout->options.moe_prefill || a->plan.stream!=v->stream)return bad(e,"MoE does not match original buffer window");
    lie_cuda_moe_args b=*a;const lie_cuda_span *p=v->tensors;b.x=p[LIE_QWB_MIXED];b.logits=p[LIE_QWB_MOE_LOGITS];b.weights=p[LIE_QWB_MOE_WTS];b.act=p[LIE_QWB_MOE_ACT];b.pair_output=p[LIE_QWB_MOE_Y];
    b.plan.picks=p[LIE_QWB_MOE_PICK];b.plan.members=p[LIE_QWB_MOE_MEMBERS];b.plan.items=p[LIE_QWB_MOE_ITEMS];b.plan.counts=v->moe_counts_backing;
    b.plan.rank=p[LIE_QWB_MOE_RANK];b.plan.hist=p[LIE_QWB_MOE_HIST];
    lie_cuda_moe_sizes z;lie_status r=lie_cuda_moe_pairs_validate(&b,&z,e);if(r==LIE_OK)*a=b;return r;
}
lie_status lie_cuda_qwen_buffers_group_plan(const lie_qwen_mlx_config *c,const lie_cuda_qwen_buffers_group_options *o,lie_cuda_qwen_buffers_group_layout *out,lie_error *e) {
    if(!o || !out || o->abi_version!=1 || o->struct_bytes!=sizeof(*o) || !o->slots || o->slots>65535 || o->depth>65534 ||
       !o->prefill_rows || o->has_mtp>1 || o->converged>1)return bad(e,"Invalid original Qwen buffer group ABI or dimensions");
    uint64_t rows=(uint64_t)o->slots*(o->depth+1),prompt=o->prefill_rows+(o->converged?rows:0);
    if(rows>65535 || prompt>65535)return bad(e,"Original Qwen buffer group window exceeds integer bounds");
    lie_cuda_qwen_buffers_group_layout l={.present={1,o->has_mtp,1},.metadata_bytes=sizeof(lie_cuda_qwen_buffers_group)};
    for(uint32_t role=0;role<LIE_QWB_GROUP_COUNT;++role)if(l.present[role]) {
        lie_cuda_qwen_buffers_options child={1,sizeof(child),(uint32_t)(role==LIE_QWB_PREFILL?prompt:rows),o->capacity,role==LIE_QWB_PREFILL,
            role==LIE_QWB_DECODE?1:2,1,o->head_vocab,UINT64_MAX,UINT64_MAX,UINT64_MAX};
        lie_status r=lie_cuda_qwen_buffers_plan(c,&child,&l.roles[role],e);if(r!=LIE_OK)return r;
        l.device_tensor_bytes+=l.roles[role].device_tensor_bytes;l.device_allocation_bytes+=l.roles[role].device_allocation_bytes;
        l.pinned_bytes+=l.roles[role].pinned_bytes;l.metadata_bytes+=l.roles[role].metadata_bytes;
    }
    if(l.device_allocation_bytes>o->device_budget_bytes || l.pinned_bytes>o->pinned_budget_bytes || l.metadata_bytes>o->metadata_budget_bytes) {
        if(e)snprintf(e->message,sizeof(e->message),"Original Qwen buffer group exceeds admitted resource budgets");
        return LIE_RESOURCE_LIMIT;
    }
    *out=l;return LIE_OK;
}
