/* SPDX-License-Identifier: MIT */
/* Bind TensorFold Qwen4Exp transient decoder workspaces to one planned arena. */
#include "lie/cuda_qwen4exp_workspace.h"
#include "qwen4exp_workspace_bind_internal.h"
#include "lie/cuda_q8_0_mm.h"
#include "lie/cuda_qwen_bf16_mm.h"
#include "lie/cuda_qwen4exp_scalar_mm.h"
#include "lie/cuda_ds4_dense_prefill.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum {
    FAMILY_REC_ATTN=1,FAMILY_REC_GDN=2,FAMILY_REC_FFN=3,FAMILY_REC_MOE=4,
    FAMILY_QSA_ATTN=5,FAMILY_QSA_MAIN=6,FAMILY_QSA_FFN=7,FAMILY_QSA_MOE=8,
    FAMILY_PLE=9,FAMILY_PLE_WORDS=10,FAMILY_HEAD=11,
    FAMILY_Q8_PARTIALS=12,FAMILY_ATTN_NORM=13,ARENA_REQUEST_LIMIT=128
};
enum {
    RO_NORMED,RO_DOWN_LOGITS,RO_INJECT_LOGITS,RO_ACTIVATIONS,
    RO_UP_OUTPUT,RO_MIXED,RO_INJECTION,RO_SLOT_COUNT
};
enum {
    GDN_PROJECTED,GDN_PACKED,GDN_VALUE,GDN_BRANCH,
    GDN_CORE_SUMS,GDN_CORE_Q,GDN_CORE_K,GDN_CORE_V,
    GDN_CORE_G,GDN_CORE_BETA,GDN_CORE_Y,GDN_SLOT_COUNT
};
static const uint32_t gdn_core_fields[]={LIE_GDN_SUMS,LIE_GDN_Q,LIE_GDN_K,
    LIE_GDN_V,LIE_GDN_G,LIE_GDN_BETA,LIE_GDN_Y};
enum {
    MOE_ROUTER_LOGITS,MOE_SHARED_LOGIT,MOE_LOGITS,MOE_EXPERT_IDS,
    MOE_ROUTE_WEIGHTS,MOE_ROUTED_ACTIVATIONS,MOE_SHARED_GATE_LOGITS,
    MOE_SHARED_UP_LOGITS,MOE_SHARED_ACTIVATIONS,MOE_SHARED_DOWN,
    MOE_EXPERT_OUTPUTS,MOE_ROUTE_MEMBERS,MOE_ROUTE_ITEMS,MOE_ROUTE_COUNTS,
    MOE_ROUTE_RANK,MOE_ROUTE_HIST,MOE_SLOT_COUNT
};
enum {
    QSA_Q_PROJECTION,QSA_K_PROJECTION,QSA_V_PROJECTION,QSA_IQ_PROJECTION,
    QSA_IK_PROJECTION,QSA_PROJECTED,QSA_Q,QSA_IQ,QSA_PREP_STATUS,
    QSA_SCORES,QSA_POOL_STATUS,QSA_ROW_STATUS,QSA_SELECTION_IDS,
    QSA_SELECTION_COUNTS,QSA_SELECTION_SPARSE,QSA_SELECTION_STATUS,
    QSA_PARTIAL_O,QSA_PARTIAL_M,QSA_PARTIAL_L,QSA_ATTENTION_OUT,
    QSA_PLAN_STATUS,QSA_CHUNK_STATUS,QSA_ATTENTION_STATUS,QSA_GATE_OUT,
    QSA_GATE_SUMS,QSA_BRANCH,QSA_SLOT_COUNT
};
enum {
    PLE_X,PLE_XS,PLE_KEYS,PLE_VALUES,PLE_NK,PLE_NQ,PLE_NC,PLE_CW,
    PLE_GATED,PLE_NROW,PLE_PSS,PLE_SLOT_COUNT
};
enum { HEAD_UP_OUTPUT };

static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static uint32_t request_id(uint32_t family,uint32_t slot) { return family*32u+slot; }
static uint32_t family_lifetime(uint32_t family) {
    if(family<=FAMILY_REC_MOE)return 1u;
    if(family<=FAMILY_QSA_MOE)return 2u;
    if(family==FAMILY_HEAD||family==FAMILY_Q8_PARTIALS||family==FAMILY_ATTN_NORM)return 4u;
    return 3u;
}
static int empty(lie_cuda_span s) { return !s.data&&!s.bytes; }
static int head_up_output_bytes(const lie_qwen4exp_config *c,uint32_t rows,
    uint64_t *out) {
    if(!c||!c->hidden||!c->hc_streams||!rows||!out)return 0;
    const uint64_t wide=(uint64_t)c->hidden*c->hc_streams;
    if(wide>UINT64_MAX/2u||(uint64_t)rows>UINT64_MAX/(wide*2u))return 0;
    *out=(uint64_t)rows*wide*2u;return 1;
}
static int ple_weight_slot(uint32_t index) {
    return index==LIE_PLE_NK||index==LIE_PLE_NQ||
           index==LIE_PLE_NC||index==LIE_PLE_CW;
}
static int same_streams(const void *expected,const void *const *streams,uint32_t count) {
    if(!expected)return 0;
    for(uint32_t i=0;i<count;++i)if(streams[i]!=expected)return 0;
    return 1;
}
static lie_status add_max(lie_cuda_qwen4exp_workspace_request *requests,
    uint32_t *count,uint32_t family,uint32_t slot,uint64_t bytes,lie_error *e) {
    if(!bytes)return LIE_OK;
    const uint32_t id=request_id(family,slot),life=family_lifetime(family);
    const uint32_t first=(family==FAMILY_PLE_WORDS||
        family==FAMILY_Q8_PARTIALS||family==FAMILY_ATTN_NORM)?0u:life;
    /* The final head consumes the last QSA FFN readout scratch after decode. */
    const uint32_t last=family==FAMILY_PLE_WORDS?3u:
        family==FAMILY_Q8_PARTIALS?4u:
        family==FAMILY_QSA_FFN?4u:life;
    for(uint32_t i=0;i<*count;++i)if(requests[i].id==id) {
        if(requests[i].first_use!=first||requests[i].last_use!=last)
            return fail(e,LIE_INVALID,"Qwen4Exp workspace family lifetime changed during planning");
        if(bytes>requests[i].bytes)requests[i].bytes=bytes;
        return LIE_OK;
    }
    if(*count>=ARENA_REQUEST_LIMIT)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp decoder exceeds workspace request capacity");
    requests[(*count)++]=(lie_cuda_qwen4exp_workspace_request){
        .id=id,.first_use=first,.last_use=last,.alignment=256u,.bytes=bytes};
    return LIE_OK;
}
static uint32_t readout_family(uint32_t family,uint32_t slot) {
    /* Inter-layer normalization is written while the preceding MoE operands
     * are still live. A shared persistent loan prevents REC/QSA arena reuse
     * from overwriting those operands at a layer-kind transition. */
    return slot==RO_NORMED&&(family==FAMILY_REC_ATTN||family==FAMILY_QSA_ATTN)?
        FAMILY_ATTN_NORM:family;
}
static lie_status add_readout(lie_cuda_qwen4exp_workspace_request *r,uint32_t *n,
    uint32_t family,const lie_cuda_qwen4exp_hc_readout_sizes *z,lie_error *e) {
    const uint64_t bytes[RO_SLOT_COUNT]={z->normed_bytes,z->down_logits_bytes,
        z->inject_logits_bytes,z->activation_bytes,z->up_output_bytes,
        z->mixed_bytes,z->injection_bytes};
    for(uint32_t i=0;i<RO_SLOT_COUNT;++i) {
        lie_status s=add_max(r,n,readout_family(family,i),i,bytes[i],e);if(s!=LIE_OK)return s;
    }
    return LIE_OK;
}
static lie_status native_projection_bytes(const lie_cuda_qwen4exp_tensor_view *weight,
    uint32_t rows,uint64_t *out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing Qwen4Exp Q8 scratch size output");
    *out=0;
    if(!weight||(!weight->rank&&!weight->encoded.data&&!weight->encoded.bytes))return LIE_OK;
    if(weight->type!=LIE_GGUF_Q8_0&&weight->type!=LIE_GGUF_BF16&&
       weight->type!=LIE_GGUF_F16&&weight->type!=LIE_GGUF_F32)return LIE_OK;
    if((weight->rank!=1u&&weight->rank!=2u)||!weight->dimensions[0]||
       weight->dimensions[0]>UINT32_MAX||
       (weight->rank==2u&&(!weight->dimensions[1]||
        weight->dimensions[1]>UINT32_MAX)))
        return fail(e,LIE_INVALID,"Qwen4Exp Q8 workspace projection has invalid dimensions");
    const uint32_t k=(uint32_t)weight->dimensions[0];
    const uint32_t outputs=weight->rank==1u?1u:(uint32_t)weight->dimensions[1];
    uint32_t split=0;
    if(weight->type==LIE_GGUF_F16||weight->type==LIE_GGUF_F32) {
        lie_status s=lie_cuda_qwen4exp_scalar_mm_partial_bytes(rows,outputs,k,out,&split,e);
#ifdef LIE_DS4_NATIVE_PREFILL_CANDIDATE
        /* HC up uses source half-component preparation inside this existing
         * phase-local loan. Reserve during planning, never during enqueue. */
        if(s==LIE_OK&&weight->type==LIE_GGUF_F16&&k==320u&&outputs==10240u) {
            const uint64_t bytes=(uint64_t)rows*1284u;
            if(bytes>*out)*out=bytes;
        }
#endif
        return s;
    }
    if(weight->type==LIE_GGUF_BF16) {
        const lie_cuda_qwen_bf16_mm_args args={
            .abi_version=LIE_CUDA_QWEN_BF16_MM_ABI,.struct_bytes=sizeof(args),
            .m=rows,.n=outputs,.k=k,.input_stride=k};
        lie_cuda_qwen_bf16_mm_sizes sizes;
        lie_status s=lie_cuda_qwen_bf16_mm_plan(&args,&sizes,e);
        if(s==LIE_OK)*out=sizes.partial_bytes;
        return s;
    }
    lie_status s=lie_cuda_q8_0_mm_partial_bytes(rows,outputs,k,out,&split,e);
    /* The optional TensorFold W8A8 prefill adapter reuses this phase-local
     * loan for int8 activations followed by one BF16 scale per row. Reserve
     * it only for a complete original tensor view and only when its owner has
     * explicitly admitted the FP8 sidecar budget. */
    if(s==LIE_OK&&weight->fp8_prefill_budget_bytes&&weight->source&&
       weight->source->info&&weight->source->info->type==LIE_GGUF_Q8_0&&
       weight->source->info->rank==2u&&weight->source->info->data_bytes==weight->encoded.bytes&&
       weight->source->info->dimensions[0]==k&&
       weight->source->info->dimensions[1]==outputs&&k%64u==0u&&outputs>=128u) {
        uint64_t activation_bytes=(uint64_t)rows*k;
        uint64_t scale_bytes=(uint64_t)rows*sizeof(float);
        if(activation_bytes>UINT64_MAX-scale_bytes)
            return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp W8A8 prefill scratch extent overflows");
        activation_bytes+=scale_bytes;
        if(activation_bytes>*out)*out=activation_bytes;
    }
#ifdef LIE_Q8_K64_DECODE
    if(s==LIE_OK&&outputs>=64u) {
        uint64_t k64_bytes=0u;uint32_t k64_split=0u;
        s=lie_cuda_q8_0_mm_k64_decode_partial_bytes(rows,outputs,k,
            &k64_bytes,&k64_split,e);
        if(s==LIE_OK&&k64_bytes>*out)*out=k64_bytes;
        (void)k64_split;
    }
#else
    /* A zero-split shape still borrows the source-policy marker so every
     * runtime Q8 projection uses BM16/32/64, rather than the no-loan API's
     * retained local-split compatibility path. It is never read or written. */
    if(s==LIE_OK&&outputs>=64u&&!*out)*out=4u;
#endif
    (void)split;return s;
}
static lie_status q8_projection_bytes(const lie_cuda_qwen4exp_tensor_view *weight,
    uint32_t rows,uint64_t *out,lie_error *e) {
    lie_status s=native_projection_bytes(weight,rows,out,e);
    if(s==LIE_OK&&weight&&weight->hc_q8_phase_mask) {
        lie_cuda_qwen4exp_tensor_view derived=lie_cuda_qwen4exp_hc_weight_phase(*weight,
            weight->hc_q8_phase_mask&1u?LIE_CUDA_QMM_DECODE:LIE_CUDA_QMM_PREFILL);
        uint64_t extra=0;s=native_projection_bytes(&derived,rows,&extra,e);
        if(s==LIE_OK&&extra>*out)*out=extra;
    }
    if(s==LIE_OK&&weight&&weight->type==LIE_GGUF_Q4_0&&rows>=32u) {
        if(weight->rank!=2u||!weight->dimensions[0]||!weight->dimensions[1]||
           weight->dimensions[0]>UINT32_MAX||weight->dimensions[1]>UINT32_MAX)
            return fail(e,LIE_INVALID,"Invalid Q4_0 prefill scratch geometry");
        lie_cuda_ds4_dense_sizes z;
        s=lie_cuda_ds4_dense_plan(rows,(uint32_t)weight->dimensions[1],
            (uint32_t)weight->dimensions[0],LIE_GGUF_Q4_0,LIE_DS4_DENSE_SOURCE,&z,e);
        if(s==LIE_OK&&z.scratch_bytes>*out)*out=z.scratch_bytes;
    }
#ifdef LIE_DS4_CUBLAS_PREFILL_CANDIDATE
    if(s==LIE_OK&&weight&&rows>=32u&&weight->rank&&
       (weight->type==LIE_GGUF_F16||weight->type==LIE_GGUF_Q8_0||
        weight->type==LIE_GGUF_F32||weight->type==LIE_GGUF_BF16)) {
        lie_cuda_ds4_dense_sizes z;
        s=lie_cuda_ds4_dense_plan(rows,weight->rank==1u?1u:(uint32_t)weight->dimensions[1],
            (uint32_t)weight->dimensions[0],weight->type,LIE_DS4_DENSE_SOURCE,&z,e);
        if(s==LIE_OK&&z.scratch_bytes>*out)*out=z.scratch_bytes;
    }
#endif
    return s;
}
/* Reserve every reachable projection, including the joined Q8 prefix. The
 * workspace can be bootstrapped with separate projections and later reused
 * with fusion, so sizing must not depend on the current phase selector. */
static lie_status gdn_projection_bytes(const lie_cuda_qwen4exp_gdn_args *a,
    uint64_t *out,lie_error *e) {
    const lie_cuda_qwen4exp_tensor_view *weights[]={&a->qkv,&a->gate,
        &a->beta,&a->alpha,&a->output};
    uint64_t bytes=0;
    for(unsigned i=0;i<5u;++i) {
        uint64_t need=0;
        lie_status s=q8_projection_bytes(weights[i],a->rows,&need,e);
        if(s!=LIE_OK)return s;
        if(need>bytes)bytes=need;
    }
    if(a->qkv.type==LIE_GGUF_Q8_0&&a->gate.type==LIE_GGUF_Q8_0) {
        lie_cuda_qwen4exp_tensor_view joint=a->qkv;
        uint64_t columns=joint.dimensions[1]+a->gate.dimensions[1];
        if(a->beta.type==LIE_GGUF_Q8_0&&a->alpha.type==LIE_GGUF_Q8_0)
            columns+=a->beta.dimensions[1]+a->alpha.dimensions[1];
        if(columns>UINT32_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Joined GDN workspace width overflows");
        joint.dimensions[1]=columns;
        uint64_t need=0;
        lie_status s=q8_projection_bytes(&joint,a->rows,&need,e);
        if(s!=LIE_OK)return s;
        if(need>bytes)bytes=need;
    }
    if(a->beta.type==LIE_GGUF_F32&&a->alpha.type==LIE_GGUF_F32) {
        lie_cuda_qwen4exp_tensor_view rates=a->beta;
        rates.dimensions[1]*=2u;
        uint64_t need=0;
        lie_status s=q8_projection_bytes(&rates,a->rows,&need,e);
        if(s!=LIE_OK)return s;
        if(need>bytes)bytes=need;
    }
    *out=bytes;return LIE_OK;
}
static lie_status add_q8_projection(lie_cuda_qwen4exp_workspace_request *r,
    uint32_t *n,const lie_cuda_qwen4exp_tensor_view *weight,uint32_t rows,
    lie_error *e) {
    uint64_t bytes=0;
    lie_status s=q8_projection_bytes(weight,rows,&bytes,e);
    return s==LIE_OK?add_max(r,n,FAMILY_Q8_PARTIALS,0,bytes,e):s;
}
static lie_status readout_q8_bytes(const lie_cuda_qwen4exp_hc_readout_args *a,
    uint64_t *out,lie_error *e) {
    const lie_cuda_qwen4exp_tensor_view *weights[]={&a->down,&a->up,
        &a->inject_weight};
    *out=0;
    for(uint32_t i=0;i<(a->has_inject?3u:2u);++i) {
        uint64_t bytes=0;
        lie_status s=q8_projection_bytes(weights[i],a->rows,&bytes,e);
        if(s!=LIE_OK)return s;
        if(bytes>*out)*out=bytes;
    }
    return LIE_OK;
}
static lie_status add_readout_q8(lie_cuda_qwen4exp_workspace_request *r,
    uint32_t *n,const lie_cuda_qwen4exp_hc_readout_args *a,lie_error *e) {
    lie_status s=add_q8_projection(r,n,&a->down,a->rows,e);if(s!=LIE_OK)return s;
    s=add_q8_projection(r,n,&a->up,a->rows,e);if(s!=LIE_OK)return s;
    if(a->has_inject)
        s=add_q8_projection(r,n,&a->inject_weight,a->rows,e);
    return s;
}
static lie_status add_moe(lie_cuda_qwen4exp_workspace_request *r,uint32_t *n,
    uint32_t family,const lie_cuda_qwen4exp_moe_sizes *z,lie_error *e) {
    const uint64_t bytes[MOE_SLOT_COUNT]={z->router_logits_bytes,z->shared_logit_bytes,
        z->logits_bytes,z->expert_id_bytes,z->route_weight_bytes,
        z->routed_activation_bytes,z->shared_gate_logits_bytes,
        z->shared_up_logits_bytes,z->shared_activation_bytes,z->shared_down_bytes,
        z->expert_output_bytes,z->route_plan.members_bytes,z->route_plan.items_bytes,
        z->route_plan.counts_bytes,z->route_plan.rank_bytes,z->route_plan.hist_bytes};
    for(uint32_t i=0;i<MOE_SLOT_COUNT;++i) {
        lie_status s=add_max(r,n,family,i,bytes[i],e);if(s!=LIE_OK)return s;
    }
    return LIE_OK;
}
static lie_status plan_recurrent(const lie_cuda_qwen4exp_recurrent_layer_args *a,
    lie_cuda_qwen4exp_workspace_request *r,uint32_t *n,lie_error *e) {
    if(a->abi_version!=LIE_CUDA_QWEN4EXP_RECURRENT_LAYER_ABI||
       a->struct_bytes!=sizeof(*a))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp recurrent workspace descriptor ABI");
    const void *streams[]={a->attention_readout.stream,a->recurrent.stream,
        a->recurrent.gdn.stream,
        a->attention_writeback.stream,a->ffn.readout.stream,a->ffn.moe.stream,
        a->ffn.grouped_writeback.stream};
    if(!same_streams(a->attention_readout.stream,streams,
        (uint32_t)(sizeof(streams)/sizeof(streams[0]))))
        return fail(e,LIE_INVALID,"Qwen4Exp recurrent workspace lifetimes require one stream per layer");
    lie_cuda_qwen4exp_hc_readout_sizes readout;
    lie_cuda_qwen4exp_gdn_sizes gdn;
    lie_cuda_gdn_sizes core;
    lie_cuda_qwen4exp_moe_sizes moe;
    lie_status s=lie_cuda_qwen4exp_hc_readout_plan(&a->attention_readout,&readout,e);
    if(s!=LIE_OK)return s;
    s=add_readout(r,n,FAMILY_REC_ATTN,&readout,e);if(s!=LIE_OK)return s;
    s=add_readout_q8(r,n,&a->attention_readout,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_gdn_plan(&a->recurrent,&gdn,e);if(s!=LIE_OK)return s;
    uint64_t projection_bytes=0;
    s=gdn_projection_bytes(&a->recurrent,&projection_bytes,e);if(s!=LIE_OK)return s;
    s=add_max(r,n,FAMILY_Q8_PARTIALS,0,projection_bytes,e);if(s!=LIE_OK)return s;
    s=lie_cuda_gdn_layout(&a->recurrent.gdn,&core,e);if(s!=LIE_OK)return s;
    const uint64_t gdn_bytes[GDN_SLOT_COUNT]={gdn.projected_bytes,
        gdn.packed_projection_bytes,gdn.value_output_bytes,gdn.branch_output_bytes,
        core.bytes[LIE_GDN_SUMS],core.bytes[LIE_GDN_Q],core.bytes[LIE_GDN_K],
        core.bytes[LIE_GDN_V],core.bytes[LIE_GDN_G],core.bytes[LIE_GDN_BETA],
        core.bytes[LIE_GDN_Y]};
    for(uint32_t i=0;i<GDN_SLOT_COUNT;++i) {
        s=add_max(r,n,FAMILY_REC_GDN,i,gdn_bytes[i],e);if(s!=LIE_OK)return s;
    }
    s=lie_cuda_qwen4exp_hc_readout_plan(&a->ffn.readout,&readout,e);if(s!=LIE_OK)return s;
    s=add_readout(r,n,FAMILY_REC_FFN,&readout,e);if(s!=LIE_OK)return s;
    s=add_readout_q8(r,n,&a->ffn.readout,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_moe_plan(&a->ffn.moe,&moe,e);if(s!=LIE_OK)return s;
    const lie_cuda_qwen4exp_tensor_view *moe_weights[]={&a->ffn.moe.router,
        &a->ffn.moe.shared_router,&a->ffn.moe.shared_gate,
        &a->ffn.moe.shared_up,&a->ffn.moe.shared_down};
    for(uint32_t i=0;i<5u;++i) {
        s=add_q8_projection(r,n,moe_weights[i],a->ffn.moe.rows,e);
        if(s!=LIE_OK)return s;
    }
    return add_moe(r,n,FAMILY_REC_MOE,&moe,e);
}
static lie_status plan_attention(const lie_cuda_qwen4exp_attention_layer_args *a,
    lie_cuda_qwen4exp_workspace_request *r,uint32_t *n,lie_error *e) {
    if(a->abi_version!=LIE_CUDA_QWEN4EXP_ATTENTION_LAYER_ABI||
       a->struct_bytes!=sizeof(*a))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp QSA workspace descriptor ABI");
    const void *streams[]={a->attention_readout.stream,a->attention.stream,
        a->attention.prep.stream,a->attention.index.stream,
        a->attention.selection.stream,a->attention.attention.stream,
        a->attention.gate.stream,a->attention_writeback.stream,
        a->ffn.readout.stream,a->ffn.moe.stream,a->ffn.grouped_writeback.stream};
    if(!same_streams(a->attention_readout.stream,streams,
        (uint32_t)(sizeof(streams)/sizeof(streams[0]))))
        return fail(e,LIE_INVALID,"Qwen4Exp QSA workspace lifetimes require one stream per layer");
    lie_cuda_qwen4exp_hc_readout_sizes readout;
    lie_cuda_qwen4exp_attention_sizes attention;
    lie_cuda_qwen4exp_moe_sizes moe;
    if((a->attention.tile_rows&&
        (empty(a->attention.tile_control)||a->attention.tile_control.bytes!=8u))||
       (!a->attention.tile_rows&&!empty(a->attention.tile_control)))
        return fail(e,LIE_INVALID,"Qwen4Exp tiled attention control must remain caller-owned U32[2]");
    lie_status s=lie_cuda_qwen4exp_hc_readout_plan(&a->attention_readout,&readout,e);
    if(s!=LIE_OK)return s;
    s=add_readout(r,n,FAMILY_QSA_ATTN,&readout,e);if(s!=LIE_OK)return s;
    s=add_readout_q8(r,n,&a->attention_readout,e);if(s!=LIE_OK)return s;
    const lie_cuda_qwen4exp_tensor_view *attention_weights[]={&a->attention.q,
        &a->attention.k,&a->attention.v,&a->attention.index_q,
        &a->attention.index_k,&a->attention.output};
    for(uint32_t i=0;i<6u;++i) {
        s=add_q8_projection(r,n,attention_weights[i],a->attention.rows,e);
        if(s!=LIE_OK)return s;
    }
    lie_cuda_qwen4exp_tensor_view joint=a->attention.q;joint.dimensions[1]=13952u;
    s=add_q8_projection(r,n,&joint,a->attention.rows,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_attention_plan(&a->attention,&attention,e);if(s!=LIE_OK)return s;
    /* Stream tables are attached after initial admission. Reserve one status
     * per row, covering the maximum cohort stream count without rebinding. */
    attention.index.pool_status=(uint64_t)a->attention.rows*sizeof(uint32_t);
    const uint64_t bytes[QSA_SLOT_COUNT]={
        attention.q_projection_bytes,attention.k_projection_bytes,
        attention.v_projection_bytes,attention.index_q_projection_bytes,
        attention.index_k_projection_bytes,attention.prep.projected,
        attention.prep.q,attention.prep.iq,attention.prep.status,
        attention.index.scores,attention.index.pool_status,attention.index.row_status,
        attention.selection.ids,attention.selection.counts,attention.selection.sparse,
        attention.selection.status,attention.attention.partial_o,
        attention.attention.partial_m,attention.attention.partial_l,
        attention.gate.input,attention.attention.plan_status,
        attention.attention.chunk_status,attention.attention.status,
        attention.gate.out,attention.gate.sums,attention.branch_output_bytes};
    for(uint32_t i=0;i<QSA_SLOT_COUNT;++i) {
        s=add_max(r,n,FAMILY_QSA_MAIN,i,bytes[i],e);if(s!=LIE_OK)return s;
    }
    s=lie_cuda_qwen4exp_hc_readout_plan(&a->ffn.readout,&readout,e);if(s!=LIE_OK)return s;
    s=add_readout(r,n,FAMILY_QSA_FFN,&readout,e);if(s!=LIE_OK)return s;
    s=add_readout_q8(r,n,&a->ffn.readout,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_moe_plan(&a->ffn.moe,&moe,e);if(s!=LIE_OK)return s;
    const lie_cuda_qwen4exp_tensor_view *moe_weights[]={&a->ffn.moe.router,
        &a->ffn.moe.shared_router,&a->ffn.moe.shared_gate,
        &a->ffn.moe.shared_up,&a->ffn.moe.shared_down};
    for(uint32_t i=0;i<5u;++i) {
        s=add_q8_projection(r,n,moe_weights[i],a->ffn.moe.rows,e);
        if(s!=LIE_OK)return s;
    }
    return add_moe(r,n,FAMILY_QSA_MOE,&moe,e);
}

lie_status lie_cuda_qwen4exp_workspace_decoder_plan(
    const lie_cuda_qwen4exp_decoder_args *a,
    lie_cuda_qwen4exp_workspace_layout *out,lie_error *e) {
    if(!a||!out||a->abi_version!=LIE_CUDA_QWEN4EXP_DECODER_ABI||
       a->struct_bytes!=sizeof(*a)||!a->model||!a->layers||!a->ple||!a->rows||
       a->layer_count!=LIE_QWEN4EXP_Q2_LAYERS)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp decoder workspace plan input");
    if(a->ple->abi_version!=LIE_CUDA_QWEN4EXP_PLE_ABI||
       a->ple->struct_bytes!=sizeof(*a->ple))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp PLE workspace descriptor ABI");
    const lie_qwen4exp_config *config=lie_qwen4exp_gguf_config(a->model);
    if(!config||config->trunk_layers!=LIE_QWEN4EXP_Q2_LAYERS||
       config->ple_layer>=config->trunk_layers||a->ple->ple.rows!=a->rows)
        return fail(e,LIE_INVALID,"Qwen4Exp workspace plan requires its validated 48-layer row profile");
    lie_cuda_qwen4exp_workspace_request requests[ARENA_REQUEST_LIMIT]={0};
    uint32_t count=0;void *stream=NULL;
    for(uint32_t i=0;i<a->layer_count;++i) {
        const lie_qwen4exp_layer *profile=lie_qwen4exp_gguf_layer(a->model,i);
        const lie_cuda_qwen4exp_decoder_layer *layer=&a->layers[i];
        if(!profile||layer->abi_version!=LIE_CUDA_QWEN4EXP_DECODER_ABI||
           layer->struct_bytes!=sizeof(*layer)||layer->kind!=profile->kind)
            return fail(e,LIE_INVALID,"Qwen4Exp workspace layer differs from the model schedule");
        void *layer_stream=NULL;lie_status s;
        if(profile->kind==LIE_QWEN4EXP_RECURRENT) {
            if(!layer->operation.recurrent)
                return fail(e,LIE_INVALID,"Qwen4Exp recurrent workspace descriptor is missing");
            const lie_cuda_qwen4exp_recurrent_layer_args *op=layer->operation.recurrent;
            if(op->attention_readout.rows!=a->rows)
                return fail(e,LIE_INVALID,"Qwen4Exp recurrent workspace rows differ from decoder");
            layer_stream=op->attention_readout.stream;
            s=plan_recurrent(op,requests,&count,e);if(s!=LIE_OK)return s;
        } else if(profile->kind==LIE_QWEN4EXP_QSA_ATTENTION) {
            if(!layer->operation.attention)
                return fail(e,LIE_INVALID,"Qwen4Exp QSA workspace descriptor is missing");
            const lie_cuda_qwen4exp_attention_layer_args *op=layer->operation.attention;
            if(op->attention_readout.rows!=a->rows)
                return fail(e,LIE_INVALID,"Qwen4Exp QSA workspace rows differ from decoder");
            layer_stream=op->attention_readout.stream;
            s=plan_attention(op,requests,&count,e);if(s!=LIE_OK)return s;
        } else return fail(e,LIE_INVALID,"Unsupported Qwen4Exp workspace layer kind");
        if(!layer_stream||(stream&&stream!=layer_stream))
            return fail(e,LIE_INVALID,"Qwen4Exp workspace reuse requires one ordered decoder stream");
        stream=layer_stream;
    }
    if(!stream||a->ple->ple.stream!=stream)
        return fail(e,LIE_INVALID,"Qwen4Exp PLE and decoder workspace must use one ordered stream");
    lie_cuda_ple_sizes ple;
    lie_status s=lie_cuda_ple_layout(&a->ple->ple,&ple,e);if(s!=LIE_OK)return s;
    s=add_q8_projection(requests,&count,&a->ple->key_weight,a->rows,e);
    if(s!=LIE_OK)return s;
    s=add_q8_projection(requests,&count,&a->ple->value_weight,a->rows,e);
    if(s!=LIE_OK)return s;
    uint64_t ple_word_elements=(uint64_t)a->rows*config->ple_heads;
    if(!config->ple_heads||!config->ple_dimension||
       ple_word_elements>UINT64_MAX/config->ple_dimension)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp PLE WORDS extent overflows");
    ple_word_elements*=config->ple_dimension;
    if(ple_word_elements>UINT64_MAX/sizeof(uint16_t))
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp PLE WORDS byte extent overflows");
    s=add_max(requests,&count,FAMILY_PLE_WORDS,0,
        ple_word_elements*sizeof(uint16_t),e);if(s!=LIE_OK)return s;
    uint64_t head_bytes;
    if(!head_up_output_bytes(config,a->rows,&head_bytes))
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp final head workspace extent overflows");
    s=add_max(requests,&count,FAMILY_HEAD,HEAD_UP_OUTPUT,head_bytes,e);
    if(s!=LIE_OK)return s;
    const uint64_t head_wide=(uint64_t)config->hidden*config->hc_streams;
    if(head_wide>UINT32_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp head projection width overflows");
    uint64_t head_q8_partials=0;uint32_t head_split=0;
    s=lie_cuda_q8_0_mm_partial_bytes(a->rows,320u,(uint32_t)head_wide,
        &head_q8_partials,&head_split,e);
    if(s!=LIE_OK)return s;
#ifdef LIE_Q8_K64_DECODE
    uint64_t head_k64_partials=0u;uint32_t head_k64_split=0u;
    s=lie_cuda_q8_0_mm_k64_decode_partial_bytes(a->rows,320u,
        (uint32_t)head_wide,&head_k64_partials,&head_k64_split,e);
    if(s!=LIE_OK)return s;
    if(head_k64_partials>head_q8_partials)head_q8_partials=head_k64_partials;
    (void)head_k64_split;
#endif
#ifdef LIE_DS4_NATIVE_PREFILL_CANDIDATE
    if((uint64_t)a->rows*1284u>head_q8_partials)head_q8_partials=(uint64_t)a->rows*1284u;
#endif
    (void)head_split;
    s=add_max(requests,&count,FAMILY_Q8_PARTIALS,0,head_q8_partials,e);
    if(s!=LIE_OK)return s;
    const uint32_t ple_index[PLE_SLOT_COUNT]={LIE_PLE_X,LIE_PLE_XS,LIE_PLE_KEYS,
        LIE_PLE_VALUES,LIE_PLE_NK,LIE_PLE_NQ,LIE_PLE_NC,LIE_PLE_CW,
        LIE_PLE_GATED,LIE_PLE_NROW,LIE_PLE_PSS};
    for(uint32_t i=0;i<PLE_SLOT_COUNT;++i) {
        if(ple_weight_slot(ple_index[i]))continue;
        s=add_max(requests,&count,FAMILY_PLE,i,ple.bytes[ple_index[i]],e);
        if(s!=LIE_OK)return s;
    }
    return lie_cuda_qwen4exp_workspace_layout_make(requests,count,out,e);
}

static lie_status span_for(const lie_cuda_qwen4exp_workspace *w,uint32_t family,
    uint32_t slot,uint64_t bytes,lie_cuda_span *target,lie_error *e) {
    if(!target||!empty(*target))
        return fail(e,LIE_INVALID,"Qwen4Exp decoder scratch must be empty before arena binding");
    if(!bytes)return LIE_OK;
    lie_cuda_span span;lie_status s=lie_cuda_qwen4exp_workspace_view(w,
        request_id(family,slot),&span,e);if(s!=LIE_OK)return s;
    if(span.bytes<bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp decoder workspace slot is smaller than its operator plan");
    *target=span;return LIE_OK;
}
static lie_status bind_readout(const lie_cuda_qwen4exp_workspace *w,uint32_t family,
    lie_cuda_qwen4exp_hc_readout_args *a,lie_error *e) {
    lie_cuda_qwen4exp_hc_readout_sizes z;
    lie_status s=lie_cuda_qwen4exp_hc_readout_plan(a,&z,e);if(s!=LIE_OK)return s;
    lie_cuda_span *targets[]={&a->normed,&a->down_logits,&a->inject_logits,
        &a->activations,&a->up_output,&a->mixed,&a->injection};
    const uint64_t bytes[]={z.normed_bytes,z.down_logits_bytes,z.inject_logits_bytes,
        z.activation_bytes,z.up_output_bytes,z.mixed_bytes,z.injection_bytes};
    for(uint32_t i=0;i<RO_SLOT_COUNT;++i) {
        s=span_for(w,readout_family(family,i),i,bytes[i],targets[i],e);if(s!=LIE_OK)return s;
    }
    uint64_t q8_bytes=0;s=readout_q8_bytes(a,&q8_bytes,e);if(s!=LIE_OK)return s;
    return span_for(w,FAMILY_Q8_PARTIALS,0,q8_bytes,&a->q8_partials,e);
}
static lie_status bind_moe(const lie_cuda_qwen4exp_workspace *w,uint32_t family,
    lie_cuda_qwen4exp_ffn_args *a,lie_error *e) {
    lie_cuda_qwen4exp_moe_sizes z;
    lie_status s=lie_cuda_qwen4exp_moe_plan(&a->moe,&z,e);if(s!=LIE_OK)return s;
    lie_cuda_span *targets[]={&a->moe.router_logits,&a->moe.shared_logit,
        &a->moe.logits,&a->moe.expert_ids,&a->moe.route_weights,
        &a->moe.routed_activations,&a->moe.shared_gate_logits,
        &a->moe.shared_up_logits,&a->moe.shared_activations,
        &a->moe.shared_down_output,&a->moe.expert_outputs,
        &a->moe.route_members,&a->moe.route_items,&a->moe.route_counts,
        &a->moe.route_rank,&a->moe.route_hist};
    const uint64_t bytes[MOE_SLOT_COUNT]={z.router_logits_bytes,z.shared_logit_bytes,
        z.logits_bytes,z.expert_id_bytes,z.route_weight_bytes,z.routed_activation_bytes,
        z.shared_gate_logits_bytes,z.shared_up_logits_bytes,z.shared_activation_bytes,
        z.shared_down_bytes,z.expert_output_bytes,z.route_plan.members_bytes,
        z.route_plan.items_bytes,z.route_plan.counts_bytes,z.route_plan.rank_bytes,
        z.route_plan.hist_bytes};
    for(uint32_t i=0;i<MOE_SLOT_COUNT;++i) {
        s=span_for(w,family,i,bytes[i],targets[i],e);if(s!=LIE_OK)return s;
    }
    const lie_cuda_qwen4exp_tensor_view *q8_weights[]={&a->moe.router,
        &a->moe.shared_router,&a->moe.shared_gate,&a->moe.shared_up,
        &a->moe.shared_down};
    uint64_t q8_bytes=0;
    for(uint32_t i=0;i<5u;++i) {
        uint64_t need=0;s=q8_projection_bytes(q8_weights[i],a->moe.rows,&need,e);
        if(s!=LIE_OK)return s;
        if(need>q8_bytes)q8_bytes=need;
    }
    s=span_for(w,FAMILY_Q8_PARTIALS,0,q8_bytes,&a->moe.q8_partials,e);
    if(s!=LIE_OK)return s;
    a->moe.x=a->readout.mixed;
    a->grouped_writeback.rows=a->readout.rows;
    a->grouped_writeback.mode=a->readout.mode;
    a->grouped_writeback.expert_output_f32=a->moe.mode==LIE_CUDA_QMM_DECODE;
    a->grouped_writeback.stream=a->readout.stream;
    a->grouped_writeback.h=a->readout.h;
    a->grouped_writeback.hout=a->readout.h;
    a->grouped_writeback.pss=a->readout.pss;
    a->grouped_writeback.expert_outputs=a->moe.expert_outputs;
    a->grouped_writeback.route_weights=a->moe.route_weights;
    a->grouped_writeback.logits=a->moe.logits;
    a->grouped_writeback.inject=a->readout.injection;
    a->grouped_writeback.fault=a->moe.status;
    return LIE_OK;
}
static lie_status bind_attention(const lie_cuda_qwen4exp_workspace *w,
    lie_cuda_qwen4exp_attention_layer_args *a,lie_error *e) {
    lie_cuda_qwen4exp_attention_sizes z;
    lie_status s=lie_cuda_qwen4exp_attention_plan(&a->attention,&z,e);if(s!=LIE_OK)return s;
    z.index.pool_status=(uint64_t)a->attention.rows*sizeof(uint32_t);
    lie_cuda_span *targets[]={&a->attention.q_projection,&a->attention.k_projection,
        &a->attention.v_projection,&a->attention.index_q_projection,
        &a->attention.index_k_projection,&a->attention.prep.projected,
        &a->attention.prep.q,&a->attention.prep.iq,&a->attention.prep.status,
        &a->attention.index.scores,&a->attention.index.pool_status,
        &a->attention.index.row_status,&a->attention.selection.ids,
        &a->attention.selection.counts,&a->attention.selection.sparse,
        &a->attention.selection.status,&a->attention.attention.partial_o,
        &a->attention.attention.partial_m,&a->attention.attention.partial_l,
        &a->attention.attention.out,&a->attention.attention.plan_status,
        &a->attention.attention.chunk_status,&a->attention.attention.status,
        &a->attention.gate.out,&a->attention.gate.sums,
        &a->attention.branch_output};
    const uint64_t bytes[QSA_SLOT_COUNT]={z.q_projection_bytes,z.k_projection_bytes,
        z.v_projection_bytes,z.index_q_projection_bytes,z.index_k_projection_bytes,
        z.prep.projected,z.prep.q,z.prep.iq,z.prep.status,z.index.scores,
        z.index.pool_status,z.index.row_status,z.selection.ids,z.selection.counts,
        z.selection.sparse,z.selection.status,z.attention.partial_o,
        z.attention.partial_m,z.attention.partial_l,z.gate.input,
        z.attention.plan_status,z.attention.chunk_status,z.attention.status,
        z.gate.out,z.gate.sums,z.branch_output_bytes};
    for(uint32_t i=0;i<QSA_SLOT_COUNT;++i) {
        s=span_for(w,FAMILY_QSA_MAIN,i,bytes[i],targets[i],e);if(s!=LIE_OK)return s;
    }
    const lie_cuda_qwen4exp_tensor_view *q8_weights[]={&a->attention.q,
        &a->attention.k,&a->attention.v,&a->attention.index_q,
        &a->attention.index_k,&a->attention.output};
    uint64_t q8_bytes=0;
    for(uint32_t i=0;i<6u;++i) {
        uint64_t need=0;s=q8_projection_bytes(q8_weights[i],a->attention.rows,&need,e);
        if(s!=LIE_OK)return s;
        if(need>q8_bytes)q8_bytes=need;
    }
    lie_cuda_qwen4exp_tensor_view joint=a->attention.q;joint.dimensions[1]=13952u;
    uint64_t joint_bytes=0;s=q8_projection_bytes(&joint,a->attention.rows,&joint_bytes,e);
    if(s!=LIE_OK)return s;
    if(joint_bytes>q8_bytes)q8_bytes=joint_bytes;
    s=span_for(w,FAMILY_Q8_PARTIALS,0,q8_bytes,&a->attention.q8_partials,e);
    if(s!=LIE_OK)return s;
    /* Reconnect aliases after moving their backing spans into the arena. */
    a->attention.index.queries=a->attention.prep.iq;
    a->attention.selection.scores=a->attention.index.scores;
    a->attention.attention.q=a->attention.prep.q;
    a->attention.attention.prep_status=a->attention.prep.status;
    a->attention.attention.selection_status=a->attention.selection.status;
    a->attention.attention.ids=a->attention.selection.ids;
    a->attention.attention.counts=a->attention.selection.counts;
    a->attention.attention.sparse=a->attention.selection.sparse;
    a->attention.gate.input=a->attention.attention.out;
    a->attention.gate.projected=a->attention.prep.projected;
    a->attention.gate.upstream_status=a->attention.tile_rows?
        (lie_cuda_span){(uint8_t *)a->attention.tile_control.data+4u,4u}:
        a->attention.attention.status;
    a->attention.x=a->attention_readout.mixed;
    a->attention_writeback.branch=a->attention.branch_output;
    a->attention_writeback.inject=a->attention_readout.injection;
    a->attention_writeback.mode=a->attention_readout.mode;
    a->attention_writeback.fault=a->attention.gate.status;
    return LIE_OK;
}
static lie_status bind_recurrent(const lie_cuda_qwen4exp_workspace *w,
    lie_cuda_qwen4exp_recurrent_layer_args *a,lie_error *e) {
    lie_cuda_qwen4exp_gdn_sizes z;
    lie_status s=lie_cuda_qwen4exp_gdn_plan(&a->recurrent,&z,e);if(s!=LIE_OK)return s;
    lie_cuda_gdn_sizes core;
    s=lie_cuda_gdn_layout(&a->recurrent.gdn,&core,e);if(s!=LIE_OK)return s;
    lie_cuda_span *targets[]={&a->recurrent.projected,&a->recurrent.packed_projection,
        &a->recurrent.value_output,&a->recurrent.branch_output};
    const uint64_t bytes[4]={z.projected_bytes,z.packed_projection_bytes,
        z.value_output_bytes,z.branch_output_bytes};
    for(uint32_t i=0;i<GDN_SLOT_COUNT;++i) {
        const uint64_t n=i<4u?bytes[i]:core.bytes[gdn_core_fields[i-4u]];
        lie_cuda_span *target=i<4u?targets[i]:
            &a->recurrent.gdn.buffers[gdn_core_fields[i-4u]];
        s=span_for(w,FAMILY_REC_GDN,i,n,target,e);if(s!=LIE_OK)return s;
    }
    uint64_t q8_bytes=0;
    s=gdn_projection_bytes(&a->recurrent,&q8_bytes,e);if(s!=LIE_OK)return s;
    s=span_for(w,FAMILY_Q8_PARTIALS,0,q8_bytes,&a->recurrent.q8_partials,e);
    if(s!=LIE_OK)return s;
    a->recurrent.x=a->attention_readout.mixed;
    a->attention_writeback.branch=a->recurrent.branch_output;
    a->attention_writeback.inject=a->attention_readout.injection;
    a->attention_writeback.mode=a->attention_readout.mode;
    a->attention_writeback.fault=a->recurrent.status;
    return LIE_OK;
}
static lie_status bind_ple(const lie_qwen4exp_gguf *model,
    const lie_cuda_qwen4exp_workspace *w,lie_cuda_qwen4exp_ple_args *a,
    lie_error *e) {
    lie_cuda_ple_sizes z;lie_status s=lie_cuda_ple_layout(&a->ple,&z,e);if(s!=LIE_OK)return s;
    const lie_qwen4exp_config *config=model?lie_qwen4exp_gguf_config(model):NULL;
    if(!config)return fail(e,LIE_INVALID,"Qwen4Exp PLE workspace has no model geometry");
    uint64_t word_elements=(uint64_t)a->ple.rows*config->ple_heads;
    if(!config->ple_heads||!config->ple_dimension||
       word_elements>UINT64_MAX/config->ple_dimension)
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp PLE WORDS extent overflows");
    word_elements*=config->ple_dimension;
    if(word_elements>UINT64_MAX/sizeof(uint16_t))
        return fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp PLE WORDS byte extent overflows");
    s=span_for(w,FAMILY_PLE_WORDS,0,word_elements*sizeof(uint16_t),
        &a->ple.buffers[LIE_PLE_WORDS],e);if(s!=LIE_OK)return s;
    const uint32_t indices[PLE_SLOT_COUNT]={LIE_PLE_X,LIE_PLE_XS,LIE_PLE_KEYS,
        LIE_PLE_VALUES,LIE_PLE_NK,LIE_PLE_NQ,LIE_PLE_NC,LIE_PLE_CW,
        LIE_PLE_GATED,LIE_PLE_NROW,LIE_PLE_PSS};
    for(uint32_t i=0;i<PLE_SLOT_COUNT;++i) {
        if(ple_weight_slot(indices[i]))continue;
        s=span_for(w,FAMILY_PLE,i,z.bytes[indices[i]],&a->ple.buffers[indices[i]],e);
        if(s!=LIE_OK)return s;
    }
    uint64_t key_bytes=0,value_bytes=0;
    s=q8_projection_bytes(&a->key_weight,a->ple.rows,&key_bytes,e);
    if(s!=LIE_OK)return s;
    s=q8_projection_bytes(&a->value_weight,a->ple.rows,&value_bytes,e);
    if(s!=LIE_OK)return s;
    return span_for(w,FAMILY_Q8_PARTIALS,0,
        key_bytes>value_bytes?key_bytes:value_bytes,&a->q8_partials,e);
}

lie_status lie_qwen4exp_workspace_decoder_bind_staged(
    const lie_cuda_qwen4exp_decoder_args *a,
    lie_cuda_qwen4exp_hc_readout_args *head_mixer,lie_cuda_qwen4exp_ple_args *ple,
    const lie_cuda_qwen4exp_workspace *w,
    const lie_cuda_qwen4exp_workspace_layout *prepared,
    lie_qwen4exp_workspace_bind_stage *staged,uint32_t capacity,lie_error *e) {
    if(!staged||capacity<LIE_QWEN4EXP_Q2_LAYERS||
       (uintptr_t)staged%_Alignof(lie_qwen4exp_workspace_bind_stage))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp workspace binding staging loan");
    if(!a||!head_mixer||!ple||!w||a->ple!=ple||
       a->layer_count!=LIE_QWEN4EXP_Q2_LAYERS||
       head_mixer->abi_version!=LIE_CUDA_QWEN4EXP_HC_READOUT_ABI||
       head_mixer->struct_bytes!=sizeof(*head_mixer)||
       !head_mixer->rows||head_mixer->rows>a->rows||
       !empty(head_mixer->up_output))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp decoder workspace bind input");
    lie_cuda_qwen4exp_workspace_layout expected;
    lie_status s=LIE_OK;
    if(!prepared) {
        s=lie_cuda_qwen4exp_workspace_decoder_plan(a,&expected,e);
        if(s!=LIE_OK)return s;
        prepared=&expected;
    }
    s=lie_cuda_qwen4exp_workspace_require_layout(w,prepared,e);if(s!=LIE_OK)return s;
    void *stream=NULL;s=lie_cuda_qwen4exp_workspace_stream(w,&stream,e);if(s!=LIE_OK)return s;
    lie_cuda_qwen4exp_ple_args staged_ple=*ple;
    lie_cuda_qwen4exp_hc_readout_args staged_head=*head_mixer;
    for(uint32_t i=0;i<a->layer_count;++i) {
        const lie_cuda_qwen4exp_decoder_layer *layer=&a->layers[i];
        if(layer->kind==LIE_QWEN4EXP_RECURRENT) {
            lie_cuda_qwen4exp_recurrent_layer_args *op=layer->operation.recurrent;
            if(!op||op->attention_readout.stream!=stream) {
                s=fail(e,LIE_INVALID,"Qwen4Exp recurrent layer does not use the arena queue");goto done;
            }
            staged[i].recurrent=*op;
            lie_cuda_qwen4exp_recurrent_layer_args *r=&staged[i].recurrent;
            s=bind_readout(w,FAMILY_REC_ATTN,&r->attention_readout,e);if(s!=LIE_OK)goto done;
            s=bind_recurrent(w,r,e);if(s!=LIE_OK)goto done;
            s=bind_readout(w,FAMILY_REC_FFN,&r->ffn.readout,e);if(s!=LIE_OK)goto done;
            /* bind_moe reconnects the FFN aliases after its readout is bound. */
            s=bind_moe(w,FAMILY_REC_MOE,&r->ffn,e);if(s!=LIE_OK)goto done;
        } else if(layer->kind==LIE_QWEN4EXP_QSA_ATTENTION) {
            lie_cuda_qwen4exp_attention_layer_args *op=layer->operation.attention;
            if(!op||op->attention_readout.stream!=stream) {
                s=fail(e,LIE_INVALID,"Qwen4Exp QSA layer does not use the arena queue");goto done;
            }
            staged[i].attention=*op;
            lie_cuda_qwen4exp_attention_layer_args *q=&staged[i].attention;
            s=bind_readout(w,FAMILY_QSA_ATTN,&q->attention_readout,e);if(s!=LIE_OK)goto done;
            s=bind_attention(w,q,e);if(s!=LIE_OK)goto done;
            s=bind_readout(w,FAMILY_QSA_FFN,&q->ffn.readout,e);if(s!=LIE_OK)goto done;
            s=bind_moe(w,FAMILY_QSA_MOE,&q->ffn,e);if(s!=LIE_OK)goto done;
        } else {s=fail(e,LIE_INVALID,"Unsupported Qwen4Exp workspace layer kind");goto done;}
    }
    if(staged_ple.ple.stream!=stream) {
        s=fail(e,LIE_INVALID,"Qwen4Exp PLE does not use the arena queue");goto done;
    }
    uint64_t head_bytes;
    const lie_qwen4exp_config *config=lie_qwen4exp_gguf_config(a->model);
    if(!head_up_output_bytes(config,a->rows,&head_bytes)) {
        s=fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp final head workspace extent overflows");goto done;
    }
    s=span_for(w,FAMILY_HEAD,HEAD_UP_OUTPUT,head_bytes,
        &staged_head.up_output,e);if(s!=LIE_OK)goto done;
    const uint64_t head_wide=(uint64_t)config->hidden*config->hc_streams;
    if(head_wide>UINT32_MAX) {
        s=fail(e,LIE_RESOURCE_LIMIT,"Qwen4Exp head projection width overflows");goto done;
    }
    uint64_t head_q8_partials=0;uint32_t head_split=0;
    s=lie_cuda_q8_0_mm_partial_bytes(staged_head.rows,320u,
        (uint32_t)head_wide,&head_q8_partials,&head_split,e);
    if(s!=LIE_OK)goto done;
#ifdef LIE_Q8_K64_DECODE
    uint64_t head_k64_partials=0u;uint32_t head_k64_split=0u;
    s=lie_cuda_q8_0_mm_k64_decode_partial_bytes(staged_head.rows,320u,
        (uint32_t)head_wide,&head_k64_partials,&head_k64_split,e);
    if(s!=LIE_OK)goto done;
    if(head_k64_partials>head_q8_partials)head_q8_partials=head_k64_partials;
    (void)head_k64_split;
#endif
#ifdef LIE_DS4_NATIVE_PREFILL_CANDIDATE
    if((uint64_t)a->rows*1284u>head_q8_partials)head_q8_partials=(uint64_t)a->rows*1284u;
#endif
    (void)head_split;
    s=span_for(w,FAMILY_Q8_PARTIALS,0,head_q8_partials,
        &staged_head.q8_partials,e);if(s!=LIE_OK)goto done;
    s=bind_ple(a->model,w,&staged_ple,e);if(s!=LIE_OK)goto done;
    for(uint32_t i=0;i<a->layer_count;++i) {
        if(a->layers[i].kind==LIE_QWEN4EXP_RECURRENT)
            *a->layers[i].operation.recurrent=staged[i].recurrent;
        else *a->layers[i].operation.attention=staged[i].attention;
    }
    *ple=staged_ple;
    *head_mixer=staged_head;
done:
    return s;
}

/* Compatibility entry point for callers without persistent staging. Runtime
 * submission uses the bounded private loan above, allocated with its owner. */
lie_status lie_cuda_qwen4exp_workspace_decoder_bind(
    const lie_cuda_qwen4exp_decoder_args *a,
    lie_cuda_qwen4exp_hc_readout_args *head_mixer,lie_cuda_qwen4exp_ple_args *ple,
    const lie_cuda_qwen4exp_workspace *w,lie_error *e) {
    lie_qwen4exp_workspace_bind_stage *staged=calloc(
        LIE_QWEN4EXP_Q2_LAYERS,sizeof(*staged));
    if(!staged)return fail(e,LIE_RESOURCE_LIMIT,"Cannot stage Qwen4Exp workspace bindings");
    lie_status s=lie_qwen4exp_workspace_decoder_bind_staged(a,head_mixer,ple,w,NULL,
        staged,LIE_QWEN4EXP_Q2_LAYERS,e);
    free(staged);return s;
}
