/* SPDX-License-Identifier: MIT */
/* Batched numerical prefill for the C17 GLM session. A block is evaluated
 * layer by layer over every token, with one persistent KDA/DSA frontier. */
#include "session_ops.h"
#include "phase_policy.h"
#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <string.h>
#if LIE_GLM53_BATCH_PREFILL
static lie_status batch_matrix(lie_glm53_session *s,unsigned layer,
    lie_glm53_role role,buffer *out,const buffer *x,uint32_t tokens,
    int routed,int unique,const lie_glm53_gpu_routes_ticket *ticket,lie_error *e) {
    const lie_gguf_tensor *t=lie_glm53_weight(s->model,layer,role);
    if(!t || t->rank<2 || t->rank>3)
        return fail(e,LIE_BACKEND_FAILED,"Missing Flash batched matrix binding");
    const buffer *w=layer==LIE_GLM53_GLOBAL_LAYER?s->global[role]:s->weights[layer][role];
    const lie_glm53_batch_matrix_request request={
        t,role,tokens,routed!=0,unique!=0,
        LIE_GLM53_Q8_RECON_HGEMM,LIE_GLM53_BF16_MATRIX,LIE_GLM53_ROUTER_MATRIX};
    const lie_glm53_batch_matrix_route route=
        lie_glm53_batch_matrix_route_make(&request);
#if LIE_GLM53_Q8_RECON_HGEMM
    if(route==GLM53_BATCH_Q8_RECON) {
        lie_glm53_q8_recon_plan recon;
        lie_status status=lie_glm53_q8_recon_plan_make((uint32_t)t->ne[0],
            (uint32_t)t->ne[1],tokens,&recon,e);
        if(status!=LIE_OK)return status;
        if(recon.workspace_bytes>s->batch_plan.bytes[GB_EXPERT])
            return fail(e,LIE_RESOURCE_LIMIT,"Flash Q8 reconstruction scratch exceeds plan");
        return observed_matrix(s,role,GLM53_LAUNCH_BATCH_Q8_RECON,
            lie_glm53_gpu_q8_reconstruct(s->gpu,&recon,out,w,x,
                s->batch[GB_EXPERT],e));
    }
#endif
    if(route==GLM53_BATCH_Q8_DENSE) {
        lie_glm53_dense_plan p;
        lie_status status=lie_glm53_dense_plan_make((uint32_t)t->ne[0],
            (uint32_t)t->ne[1],tokens,&p,e);
        if(status!=LIE_OK)return status;
        if(p.scratch_bytes>s->batch_plan.bytes[GB_SCRATCH])
            return fail(e,LIE_RESOURCE_LIMIT,"Flash Q8 dense scratch exceeds plan");
        const lie_glm53_dense_projection group={out,w};
        return observed_matrix(s,role,GLM53_LAUNCH_BATCH_Q8_DENSE,
            lie_glm53_gpu_qwen_dense(s->gpu,&p,s->batch[GB_SCRATCH],x,&group,1,e));
    }
    if(route==GLM53_BATCH_QWEN_MMQ) {
        lie_glm53_mmq_plan p;
        lie_status status=lie_glm53_mmq_plan_make(t->type,(uint32_t)t->ne[0],
            (uint32_t)t->ne[1],tokens,routed?288:1,routed?8:1,
            (uint32_t)unique,0,&p,e);
        if(status!=LIE_OK)return status;
        if(((p.packed_bytes+255u)&~(size_t)255u)>s->batch_plan.bytes[GB_SCRATCH])
            return fail(e,LIE_RESOURCE_LIMIT,"Flash batched matrix scratch exceeds plan");
        if(routed) {
            const lie_glm53_mmq_projection d={p,out,w};
            return observed_matrix(s,role,GLM53_LAUNCH_BATCH_QWEN_MMQ,
                lie_glm53_gpu_qwen_mmq_group(s->gpu,s->batch[GB_SCRATCH],x,&d,1,ticket,e));
        }
        return observed_matrix(s,role,GLM53_LAUNCH_BATCH_QWEN_MMQ,
            lie_glm53_gpu_qwen_mmq(s->gpu,&p,out,s->batch[GB_SCRATCH],w,x,
                NULL,e));
    }
    if(route==GLM53_BATCH_INVALID_BANK)
        return fail(e,LIE_BACKEND_FAILED,"Unexpected Flash batched matrix banks");
    if(route==GLM53_BATCH_UNSUPPORTED)
        return fail(e,LIE_UNSUPPORTED,"Unsupported Flash batched fallback projection");
    if(route==GLM53_BATCH_BF16_MATRIX || route==GLM53_BATCH_BF16_DIRECT) {
#if LIE_GLM53_BF16_MATRIX
        if(route==GLM53_BATCH_BF16_MATRIX)
            return observed_matrix(s,role,GLM53_LAUNCH_BATCH_BF16_MATRIX,
                lie_glm53_gpu_bf16_matrix(s->gpu,out,w,(uint32_t)t->ne[0],
                    (uint32_t)t->ne[1],x,tokens,e));
#endif
        return observed_matrix(s,role,GLM53_LAUNCH_BATCH_BF16_DIRECT,
            lie_glm53_gpu_bf16_batch(s->gpu,out,w,(uint32_t)t->ne[0],
                (uint32_t)t->ne[1],x,tokens,e));
    }
    /* Keep the F32 router's original tree and activation precision. */
    if(route==GLM53_BATCH_ROUTER_MATRIX ||
       route==GLM53_BATCH_ROUTER_DIRECT) {
#if LIE_GLM53_ROUTER_MATRIX
        if(route==GLM53_BATCH_ROUTER_MATRIX)
            return observed_matrix(s,role,GLM53_LAUNCH_BATCH_ROUTER_MATRIX,
                lie_glm53_gpu_router_matrix(s->gpu,out,w,(uint32_t)t->ne[0],
                    (uint32_t)t->ne[1],x,tokens,e));
#endif
        return observed_matrix(s,role,GLM53_LAUNCH_BATCH_ROUTER_DIRECT,
            lie_glm53_gpu_direct_batch(s->gpu,out,w,t->type,
                (uint32_t)t->ne[0],(uint32_t)t->ne[1],x,tokens,e));
    }
    return fail(e,LIE_UNSUPPORTED,"Unsupported Flash direct batch projection role");
}
static lie_status batch_matrix_pair(lie_glm53_session *s,unsigned layer,
    lie_glm53_role a,lie_glm53_role b,buffer *out_a,buffer *out_b,const buffer *x,
    uint32_t tokens,int routed,const lie_glm53_gpu_routes_ticket *ticket,lie_error *e) {
    const lie_gguf_tensor *t[2]={lie_glm53_weight(s->model,layer,a),lie_glm53_weight(s->model,layer,b)};
    buffer *out[2]={out_a,out_b};const lie_glm53_role role[2]={a,b};
    const lie_glm53_batch_matrix_pair_route pair_route=
        lie_glm53_batch_matrix_pair_route_make(t[0],t[1],routed!=0);
    if(pair_route==GLM53_BATCH_PAIR_Q8_DENSE) {
        lie_glm53_dense_plan p;
        lie_status status=lie_glm53_dense_plan_make((uint32_t)t[0]->ne[0],
            (uint32_t)t[0]->ne[1],tokens,&p,e);
        if(status!=LIE_OK)return status;
        if(p.scratch_bytes>s->batch_plan.bytes[GB_SCRATCH])
            return fail(e,LIE_RESOURCE_LIMIT,"Flash paired Q8 scratch exceeds plan");
        const lie_glm53_dense_projection group[2]={{out_a,s->weights[layer][a]},
            {out_b,s->weights[layer][b]}};
        lie_status launched=lie_glm53_gpu_qwen_dense(s->gpu,&p,
            s->batch[GB_SCRATCH],x,group,2,e);
        if(launched==LIE_OK) {
            observed_matrix(s,a,GLM53_LAUNCH_BATCH_Q8_PAIR,launched);
            observed_matrix(s,b,GLM53_LAUNCH_BATCH_Q8_PAIR,launched);
        }
        return launched;
    }
    lie_glm53_mmq_projection d[2];
    for(unsigned i=0;i<2;++i) {
        if(!t[i] || t[i]->rank!=(routed?3u:2u) || (routed && t[i]->ne[2]!=288))
            return fail(e,LIE_BACKEND_FAILED,"Missing Flash paired matrix binding");
        lie_status status=lie_glm53_mmq_plan_make(t[i]->type,(uint32_t)t[i]->ne[0],
            (uint32_t)t[i]->ne[1],tokens,routed?288:1,routed?8:1,0,0,&d[i].plan,e);
        if(status!=LIE_OK)return status;
        d[i].out=out[i];d[i].weights=s->weights[layer][role[i]];
    }
    lie_status launched=lie_glm53_gpu_qwen_mmq_group(s->gpu,
        s->batch[GB_SCRATCH],x,d,2,ticket,e);
    if(launched==LIE_OK) {
        observed_matrix(s,a,GLM53_LAUNCH_BATCH_MMQ_PAIR,launched);
        observed_matrix(s,b,GLM53_LAUNCH_BATCH_MMQ_PAIR,launched);
    }
    return launched;
}
static lie_status batch_heads(lie_glm53_session *s,unsigned layer,lie_glm53_role role,
    buffer *out,const buffer *x,uint32_t n,lie_error *e) {
    const lie_gguf_tensor *t=lie_glm53_weight(s->model,layer,role);
    lie_glm53_heads_binding binding;
    if(!lie_glm53_heads_binding_make(role,t,&binding))
        return fail(e,LIE_BACKEND_FAILED,"Unexpected Flash per-head matrix binding");
    lie_glm53_mmq_heads_plan p;
    lie_status status=lie_glm53_mmq_heads_make(t->type,binding.k,binding.m,64,n,0,&p,e);
    if(status!=LIE_OK)return status;
    if(p.scratch_bytes>s->batch_plan.bytes[GB_SCRATCH])
        return fail(e,LIE_RESOURCE_LIMIT,"Flash per-head matrix scratch exceeds plan");
    return observed_matrix(s,role,GLM53_LAUNCH_BATCH_HEADS,
        lie_glm53_gpu_qwen_heads(s->gpu,&p,out,s->batch[GB_SCRATCH],
            s->weights[layer][role],x,e));
}
#define BD(call) do {lie_status bs=(call);if(bs!=LIE_OK)return bs;} while(0)
#define BM(role,out,x) batch_matrix(s,layer,(role),b[(out)],b[(x)],n,0,0,NULL,e)
lie_status lie_glm53_session_mtp_prime_batch(lie_glm53_session *s,uint32_t position,
    uint32_t n,lie_error *e) {
    buffer **b=s->batch;
    lie_status status=lie_glm53_gpu_embedding_batch(s->gpu,b[GB_COLLAPSED],
        s->global[LIE_GLM53_TOKEN_EMBD],b[GB_TOKENS],n,e);
#if LIE_GLM53_MTP_PRIME_NORMS
    /* HC0 may point at FLAT's HC2 backing after the residual-buffer swaps. */
    if(status==LIE_OK)status=lie_glm53_gpu_rms_batch(s->gpu,b[GB_NORM],
        b[GB_COLLAPSED],s->weights[45][LIE_GLM53_NEXTN_ENORM],4096,n,e);
    if(status==LIE_OK)status=lie_glm53_gpu_rms_batch(s->gpu,b[GB_HC1],
        b[GB_HC1],s->weights[45][LIE_GLM53_NEXTN_HNORM],4096,n,e);
    if(status==LIE_OK)status=lie_glm53_gpu_concat_batch(s->gpu,b[GB_FLAT],
        b[GB_NORM],b[GB_HC1],4096,n,e);
#else
    if(status==LIE_OK)status=lie_glm53_gpu_rms_batch(s->gpu,b[GB_HC0],
        b[GB_COLLAPSED],s->weights[45][LIE_GLM53_NEXTN_ENORM],4096,n,e);
    if(status==LIE_OK)status=lie_glm53_gpu_concat_batch(s->gpu,b[GB_FLAT],
        b[GB_COLLAPSED],b[GB_HC1],4096,n,e);
#endif
    if(status==LIE_OK)status=batch_matrix(s,45,LIE_GLM53_NEXTN_EH_PROJ,
        b[GB_COLLAPSED],b[GB_FLAT],n,0,0,NULL,e);
    if(status==LIE_OK)status=lie_glm53_gpu_rms_batch(s->gpu,b[GB_NORM],
        b[GB_COLLAPSED],s->weights[45][LIE_GLM53_ATTN_NORM],4096,n,e);
    if(status==LIE_OK)status=batch_matrix(s,45,LIE_GLM53_ATTN_KV_A_MQA,
        b[GB_KV],b[GB_NORM],n,0,0,NULL,e);
    if(status==LIE_OK)status=lie_glm53_gpu_rms_batch(s->gpu,b[GB_KV_NORM],
        b[GB_KV],s->weights[45][LIE_GLM53_ATTN_KV_A_NORM],512,n,e);
    if(status==LIE_OK)status=batch_matrix(s,45,LIE_GLM53_INDEXER_ATTN_K,
        b[GB_INDEX_RAW],b[GB_NORM],n,0,0,NULL,e);
    if(status==LIE_OK)status=batch_matrix(s,45,LIE_GLM53_INDEXER_POOL_GATE,
        b[GB_INDEX_GATE],b[GB_NORM],n,0,0,NULL,e);
    if(status==LIE_OK)status=lie_glm53_gpu_dsa_cache_batch(s->gpu,b,
        s->mtp_latent,s->mtp_pool,s->mtp_tail,
        s->weights[45][LIE_GLM53_INDEXER_K_NORM],
        s->weights[45][LIE_GLM53_INDEXER_K_NORM_BIAS],
        s->weights[45][LIE_GLM53_INDEXER_POOL_APE],position,n,s->context,e);
    return status;
}
static lie_status batch_hc_pre(lie_glm53_session *s,unsigned layer,
    buffer *residual,int ffn,uint32_t n,lie_error *e) {
    buffer **b=s->batch;
    const lie_glm53_hc_plan plan=lie_glm53_hc_plan_make(
        (lie_glm53_hc_request){.ffn=ffn!=0,.tokens=n,
            .fused_prefill=LIE_GLM53_HC_FUSED_PREFILL});
#if LIE_GLM53_HC_FUSED_PREFILL
    if(plan.mode==GLM53_HC_FUSED_PREFILL) {
        lie_status launched=lie_glm53_gpu_hc_fused_prefill(s->gpu,b[GB_NORM],b[GB_SPLIT],b[GB_SCRATCH],
            residual,s->weights[layer][plan.fn],s->weights[layer][plan.scale],
            s->weights[layer][plan.base],s->weights[layer][plan.norm],n,e);
        return observed_matrix(s,plan.fn,GLM53_LAUNCH_HC_FUSED_PREFILL,launched);
    }
#endif
    BD(lie_glm53_gpu_rms_batch(s->gpu,b[GB_FLAT],residual,NULL,16384,n,e));
    BD(BM(plan.fn,GB_MIX,GB_FLAT));
    BD(lie_glm53_gpu_hc_pre_batch(s->gpu,b[GB_COLLAPSED],b[GB_SPLIT],b[GB_MIX],residual,
        s->weights[layer][plan.scale],s->weights[layer][plan.base],n,e));
    return lie_glm53_gpu_rms_batch(s->gpu,b[GB_NORM],b[GB_COLLAPSED],
        s->weights[layer][plan.norm],4096,n,e);
}
#if LIE_GLM53_KDA_QKV_F16
static lie_status batch_kda_qkv_half(lie_glm53_session *s,unsigned layer,
    uint32_t n,lie_error *e) {
    const lie_glm53_role roles[3]={LIE_GLM53_KDA_Q,LIE_GLM53_KDA_K,
        LIE_GLM53_KDA_V};
    if(!lie_glm53_kda_qkv_half_binding_matches(
        lie_glm53_weight(s->model,layer,roles[0]),
        lie_glm53_weight(s->model,layer,roles[1]),
        lie_glm53_weight(s->model,layer,roles[2])))
        return fail(e,LIE_BACKEND_FAILED,"Unexpected Flash KDA QKV binding");
    lie_glm53_mmq_projection qk[2];
    for(unsigned i=0;i<2;++i) {
        lie_status status=lie_glm53_mmq_plan_make(12,4096,8192,n,1,1,0,0,
            &qk[i].plan,e);
        if(status!=LIE_OK)return status;
        if(qk[i].plan.scratch_bytes>s->batch_plan.bytes[GB_SCRATCH])
            return fail(e,LIE_RESOURCE_LIMIT,"Flash half Q4_K scratch exceeds plan");
        qk[i].out=s->batch[i==0?GB_Q:GB_K];
        qk[i].weights=s->weights[layer][roles[i]];
    }
    lie_status status=lie_glm53_gpu_qwen_mmq_kda_half(s->gpu,
        s->batch[GB_SCRATCH],s->batch[GB_NORM],qk,2,e);
    if(status!=LIE_OK)return status;
    observed_matrix(s,LIE_GLM53_KDA_Q,GLM53_LAUNCH_KDA_QK_HALF,status);
    observed_matrix(s,LIE_GLM53_KDA_K,GLM53_LAUNCH_KDA_QK_HALF,status);
    lie_glm53_dense_plan dense;
    status=lie_glm53_dense_plan_make(4096,8192,n,&dense,e);
    if(status!=LIE_OK)return status;
    if(dense.mode!=LIE_GLM53_DENSE_I8_BK4 ||
       dense.scratch_bytes>s->batch_plan.bytes[GB_SCRATCH])
        return fail(e,LIE_RESOURCE_LIMIT,"Flash half Q8 V scratch exceeds plan");
    const lie_glm53_dense_projection v={s->batch[GB_V],
        s->weights[layer][roles[2]]};
    return observed_matrix(s,LIE_GLM53_KDA_V,GLM53_LAUNCH_KDA_V_HALF,
        lie_glm53_gpu_qwen_dense_kda_half(s->gpu,&dense,
            s->batch[GB_SCRATCH],s->batch[GB_NORM],&v,1,e));
}
#endif
static lie_status batch_kda(lie_glm53_session *s,unsigned layer,uint32_t n,
    int capture_state_history,lie_error *e) {
    buffer **b=s->batch;
#if LIE_GLM53_KDA_QKV_F16 || LIE_GLM53_KYOJIN_KDA
    const lie_glm53_kda_prefill_route route=lie_glm53_kda_prefill_route_make(
        n,LIE_GLM53_KDA_QKV_F16,LIE_GLM53_KYOJIN_KDA);
#endif
#if LIE_GLM53_KDA_QKV_F16
    if(route.half_qkv) {
        BD(batch_kda_qkv_half(s,layer,n,e));
    } else
#endif
    {
        BD(batch_matrix_pair(s,layer,LIE_GLM53_KDA_Q,LIE_GLM53_KDA_K,
            b[GB_Q],b[GB_K],b[GB_NORM],n,0,NULL,e));
        BD(BM(LIE_GLM53_KDA_V,GB_V,GB_NORM));
    }
    BD(BM(LIE_GLM53_KDA_F_A,GB_LOWRANK,GB_NORM));
    BD(BM(LIE_GLM53_KDA_F_B,GB_GATE,GB_LOWRANK));BD(BM(LIE_GLM53_KDA_BETA,GB_BETA,GB_NORM));
    BD(BM(LIE_GLM53_KDA_G_A,GB_LOWRANK,GB_NORM));BD(BM(LIE_GLM53_KDA_G_B,GB_OUT_GATE,GB_LOWRANK));
    buffer *inputs[GLM_KDA_BUFFERS]={b[GB_KDA_OUT],s->conv[layer],s->recurrent[layer],
        b[GB_Q],b[GB_K],b[GB_V],b[GB_GATE],b[GB_BETA],b[GB_OUT_GATE],
        s->weights[layer][LIE_GLM53_KDA_Q_CONV],s->weights[layer][LIE_GLM53_KDA_K_CONV],
        s->weights[layer][LIE_GLM53_KDA_V_CONV],s->weights[layer][LIE_GLM53_KDA_A_LOG],
        s->weights[layer][LIE_GLM53_KDA_DT_BIAS],s->weights[layer][LIE_GLM53_KDA_O_NORM]};
#if LIE_GLM53_KYOJIN_KDA
    if(route.chunk) {
        lie_glm53_kda_chunk_plan plan;
        BD(lie_glm53_kda_chunk_make(64,n,&plan,e));
        if(plan.workspace_bytes>s->batch_plan.bytes[GB_EXPERT])
            return fail(e,LIE_RESOURCE_LIMIT,"Flash chunk KDA scratch exceeds plan");
        /* The previous layer's expert output has been consumed before this
         * layer. FIFO submission owns this existing allocation through the
         * KDA state/history publication and the subsequent FFN reuse. */
#if LIE_GLM53_KDA_PACK_OUTPUT
        const lie_gguf_tensor *output=lie_glm53_weight(s->model,layer,LIE_GLM53_KDA_OUTPUT);
        if(!lie_glm53_kda_packed_output_binding_matches(output))
            return fail(e,LIE_BACKEND_FAILED,"Unexpected packed Flash KDA output projection");
        lie_glm53_dense_plan dense;
        BD(lie_glm53_dense_plan_make(8192,4096,n,&dense,e));
        if(dense.mode==LIE_GLM53_DENSE_F16 ||
           dense.scratch_bytes>s->batch_plan.bytes[GB_SCRATCH])
            return fail(e,LIE_RESOURCE_LIMIT,"Packed Flash KDA output exceeds plan");
#if LIE_GLM53_KDA_QKV_F16
        if(route.half_qkv)
            BD(lie_glm53_gpu_kda_chunk_packed_half(s->gpu,inputs,b[GB_EXPERT],
                b[GB_SCRATCH],64,n,e));
        else
#endif
            BD(lie_glm53_gpu_kda_chunk_packed(s->gpu,inputs,b[GB_EXPERT],
                b[GB_SCRATCH],64,n,e));
        const lie_glm53_dense_projection group={b[GB_ATTN],
            s->weights[layer][LIE_GLM53_KDA_OUTPUT]};
        return lie_glm53_gpu_qwen_dense_prepared(s->gpu,&dense,b[GB_SCRATCH],
            &group,e);
#else
#if LIE_GLM53_KDA_QKV_F16
        if(route.half_qkv)
            BD(lie_glm53_gpu_kda_chunk_half(s->gpu,inputs,b[GB_EXPERT],64,n,e));
        else
#endif
            BD(lie_glm53_gpu_kda_chunk(s->gpu,inputs,b[GB_EXPERT],64,n,e));
#endif
    } else
#endif
    BD(lie_glm53_gpu_kda_prefill(s->gpu,inputs,
        capture_state_history?s->mtp_history_conv_store[layer]:NULL,
        capture_state_history?s->mtp_history_recurrent_store[layer]:NULL,64,n,e));
    return BM(LIE_GLM53_KDA_OUTPUT,GB_ATTN,GB_KDA_OUT);
}
static lie_status batch_dsa(lie_glm53_session *s,unsigned layer,
    uint32_t position,uint32_t n,int capture_state_history,lie_error *e) {
    buffer **b=s->batch;
    const lie_glm53_dsa_route route=lie_glm53_dsa_route_make(
        (lie_glm53_dsa_request){.position=position,.tokens=n,
            .capture_state_history=capture_state_history!=0});
    BD(BM(LIE_GLM53_ATTN_Q_A,GB_Q_RANK,GB_NORM));
    BD(lie_glm53_gpu_rms_batch(s->gpu,b[GB_Q_NORM],b[GB_Q_RANK],
        s->weights[layer][LIE_GLM53_ATTN_Q_A_NORM],1536,n,e));
    BD(BM(LIE_GLM53_ATTN_Q_B,GB_DSA_Q,GB_Q_NORM));
    BD(BM(LIE_GLM53_ATTN_KV_A_MQA,GB_KV,GB_NORM));
    BD(lie_glm53_gpu_rms_batch(s->gpu,b[GB_KV_NORM],b[GB_KV],
        s->weights[layer][LIE_GLM53_ATTN_KV_A_NORM],512,n,e));
    BD(BM(LIE_GLM53_INDEXER_ATTN_K,GB_INDEX_RAW,GB_NORM));
    BD(BM(LIE_GLM53_INDEXER_POOL_GATE,GB_INDEX_GATE,GB_NORM));
    if(route.project_index) {
        BD(BM(LIE_GLM53_INDEXER_ATTN_Q_B,GB_INDEX_Q,GB_Q_NORM));
        BD(BM(LIE_GLM53_INDEXER_PROJ,GB_INDEX_WEIGHTS,GB_NORM));
    }
    if(route.attention==GLM53_DSA_DENSE_MHA) {
        const lie_glm53_role roles[]={LIE_GLM53_ATTN_K_B,LIE_GLM53_ATTN_V_B};
        for(unsigned i=0;i<2;++i) {
            const lie_gguf_tensor *t=lie_glm53_weight(s->model,layer,roles[i]);
            lie_glm53_heads_binding binding;
            if(!lie_glm53_heads_binding_make(roles[i],t,&binding))
                return fail(e,LIE_BACKEND_FAILED,"Unexpected Flash dense attention Q8 binding");
        }
        BD(lie_glm53_gpu_dsa_mha_batch(s->gpu,b,s->latent[layer],s->pool[layer],s->tail[layer],
            capture_state_history?s->mtp_history_tail_store[layer]:NULL,
            s->weights[layer][LIE_GLM53_INDEXER_K_NORM],s->weights[layer][LIE_GLM53_INDEXER_K_NORM_BIAS],
            s->weights[layer][LIE_GLM53_INDEXER_POOL_APE],s->weights[layer][roles[0]],
            s->weights[layer][roles[1]],position,n,s->context,e));
    } else {
        BD(batch_heads(s,layer,LIE_GLM53_ATTN_K_B,b[GB_Q_LOW],b[GB_DSA_Q],n,e));
        if(route.attention==GLM53_DSA_VERIFY) {
            BD(lie_glm53_gpu_dsa_verify_batch(s->gpu,b,s->latent[layer],s->pool[layer],
                s->tail[layer],s->mtp_history_tail_store[layer],
                s->weights[layer][LIE_GLM53_INDEXER_K_NORM],
                s->weights[layer][LIE_GLM53_INDEXER_K_NORM_BIAS],
                s->weights[layer][LIE_GLM53_INDEXER_POOL_APE],position,n,s->context,e));
        } else {
        lie_status (*attention)(lie_glm53_gpu *,lie_glm53_gpu_buffer *const *,
            lie_glm53_gpu_buffer *,lie_glm53_gpu_buffer *,lie_glm53_gpu_buffer *,
            lie_glm53_gpu_buffer *,
            const lie_glm53_gpu_buffer *,const lie_glm53_gpu_buffer *,
            const lie_glm53_gpu_buffer *,uint32_t,uint32_t,uint32_t,lie_error *)=
            route.attention==GLM53_DSA_SPARSE?
                lie_glm53_gpu_dsa_sparse_batch:lie_glm53_gpu_dsa_batch;
        BD(attention(s->gpu,b,s->latent[layer],s->pool[layer],s->tail[layer],
            capture_state_history?s->mtp_history_tail_store[layer]:NULL,
            s->weights[layer][LIE_GLM53_INDEXER_K_NORM],s->weights[layer][LIE_GLM53_INDEXER_K_NORM_BIAS],
            s->weights[layer][LIE_GLM53_INDEXER_POOL_APE],position,n,s->context,e));
        }
#if LIE_GLM53_INDEX_CANDIDATE_DIAG
        if(route.diagnostic_sparse) {
            uint32_t counts[4096];uint64_t passing=0,live=0;
            uint32_t low=UINT32_MAX,high=0,neg_inf_cut=0,all_passing=0;
            BD(lie_glm53_gpu_read(s->gpu,b[GB_HEADS],counts,(size_t)n*sizeof(*counts),e));
            for(uint32_t t=0;t<n;++t) {
                uint32_t visible=position+t+1;
                uint32_t rows=visible>2048?visible/4:0;
                uint32_t count=counts[t]&0x7fffffffu;
                if(count>rows)return fail(e,LIE_BACKEND_FAILED,"Invalid Flash index diagnostic count");
                neg_inf_cut+=counts[t]>>31;
                all_passing+=rows && count==rows;
                passing+=count;live+=rows;
                if(count<low)low=count;
                if(count>high)high=count;
            }
            if(fprintf(stderr,"{\"schema\":\"synapse-lie.glm53-index-candidates.v2\",\"position\":%u,\"tokens\":%u,\"layer\":%u,\"passing_rows\":%llu,\"live_rows\":%llu,\"min_per_query\":%u,\"max_per_query\":%u,\"neg_inf_cut_queries\":%u,\"all_passing_queries\":%u}\n",
                position,n,layer,(unsigned long long)passing,
                (unsigned long long)live,low,high,neg_inf_cut,all_passing)<0)
                return fail(e,LIE_BACKEND_FAILED,"Cannot write Flash index diagnostic");
        }
#endif
        BD(batch_heads(s,layer,LIE_GLM53_ATTN_V_B,b[GB_HEADS],b[GB_ATTENDED],n,e));
    }
    return BM(LIE_GLM53_ATTN_OUTPUT,GB_ATTN,GB_HEADS);
}
static lie_status batch_ffn(lie_glm53_session *s,unsigned layer,uint32_t n,lie_error *e) {
    buffer **b=s->batch;
    const lie_glm53_ffn_mode mode=lie_glm53_ffn_route_make(
        (lie_glm53_ffn_request){.layer=layer,.batch=true});
    if(mode==GLM53_FFN_DENSE) {
        BD(batch_matrix_pair(s,layer,LIE_GLM53_FFN_GATE,LIE_GLM53_FFN_UP,
            b[GB_FF_GATE],b[GB_FF_UP],b[GB_NORM],n,0,NULL,e));
        BD(lie_glm53_gpu_swiglu_batch(s->gpu,b[GB_FF_MID],b[GB_FF_GATE],b[GB_FF_UP],n*12288,e));
        return BM(LIE_GLM53_FFN_DOWN,GB_FFN,GB_FF_MID);
    }
    BD(batch_matrix_pair(s,layer,LIE_GLM53_FFN_GATE_SHEXP,LIE_GLM53_FFN_UP_SHEXP,
        b[GB_FF_GATE],b[GB_FF_UP],b[GB_NORM],n,0,NULL,e));
    BD(lie_glm53_gpu_swiglu_batch(s->gpu,b[GB_FF_MID],b[GB_FF_GATE],b[GB_FF_UP],n*2048,e));
    BD(BM(LIE_GLM53_FFN_DOWN_SHEXP,GB_SHARED,GB_FF_MID));
    BD(BM(LIE_GLM53_FFN_GATE_INP,GB_ROUTE_LOGITS,GB_NORM));
    BD(lie_glm53_gpu_route_batch(s->gpu,b[GB_ROUTE_IDS],b[GB_ROUTE_WEIGHTS],
        b[GB_FAULT],b[GB_ROUTE_LOGITS],s->weights[layer][LIE_GLM53_EXP_PROBS_B_BIAS],n,e));
    lie_glm53_gpu_routes_ticket ticket;
    BD(lie_glm53_gpu_routes_begin(s->gpu,b[GB_MAPS],b[GB_ROUTE_IDS],n,288,8,&ticket,e));
    const lie_glm53_role roles[]={LIE_GLM53_FFN_GATE_EXPS,LIE_GLM53_FFN_UP_EXPS,
        LIE_GLM53_FFN_DOWN_EXPS};
    for(unsigned i=0;i<3;++i) {
        const lie_gguf_tensor *t=lie_glm53_weight(s->model,layer,roles[i]);
        if(!lie_glm53_compact_expert_binding_matches(roles[i],t))
            return fail(e,LIE_BACKEND_FAILED,"Unexpected Flash compact expert binding");
    }
    lie_glm53_routed_plan p;
    BD(lie_glm53_routed_plan_make(n,4096,2048,288,8,&p,e));
    if(p.scratch_bytes>s->batch_plan.bytes[GB_FF_UP])
        return fail(e,LIE_RESOURCE_LIMIT,"Flash compact expert scratch exceeds plan");
    /* Shared expert has consumed UP; use that same owned allocation for the
     * compact input/scaled planes. This path also owns one-token PP tails. */
    BD(lie_glm53_gpu_qwen_routed(s->gpu,&p,b[GB_EXPERT],b[GB_FF_MID],b[GB_FF_UP],
        b[GB_NORM],s->weights[layer][roles[0]],s->weights[layer][roles[1]],
        s->weights[layer][roles[2]],&ticket,e));
    BD(lie_glm53_gpu_routes_end(s->gpu,&ticket,e));
    return lie_glm53_gpu_combine_batch(s->gpu,b[GB_FFN],b[GB_EXPERT],
        b[GB_ROUTE_WEIGHTS],b[GB_SHARED],n,e);
}
#undef BM
#undef BD
lie_status lie_glm53_session_prefill_batch(lie_glm53_session *s,const int32_t *tokens,
    size_t count,float *logits,float *mtp_position_logits,
    int32_t *mtp_position_ids,float *mtp_target_hidden,
    int prime_predictor,lie_error *e) {
    const int capture_mtp=(mtp_position_logits || mtp_position_ids) && mtp_target_hidden;
    if((mtp_position_logits && mtp_position_ids) ||
       ((mtp_position_logits || mtp_position_ids)!=!!mtp_target_hidden) ||
       (!logits && !capture_mtp) ||
       (capture_mtp && (!s->mtp_enabled || count>LIE_GLM53_MTP_MAX_DRAFT)) ||
       (capture_mtp && prime_predictor) || (prime_predictor && !s->mtp_enabled))
        return fail(e,LIE_INVALID,"Invalid GLM MTP target-capture request");
    if(prime_predictor && (s->mtp_predictor_checkpoint_active ||
       s->mtp_checkpoint_active || s->mtp_position+(s->mtp_pending_valid?1u:0u)!=s->position))
        return fail(e,LIE_INVALID,"GLM MTP prompt and predictor frontiers are not aligned");
    if(atomic_load_explicit(&s->cancelled,memory_order_acquire))
        return fail(e,LIE_CANCELLED,"GLM session cancelled");
    lie_status status=lie_gguf_payload_check_identity(s->payload,e);
    if(status!=LIE_OK) {s->failed=1;return status;}
    s->phase=LIE_GLM53_PREFILL;
    uint32_t position=s->position,fault=0;size_t done=0;
    /* Neither public position nor caller logits are published for a partial
     * suffix. Any admitted failure poisons the mutated recurrent/cache state. */
    while(status==LIE_OK && done<count) {
        uint32_t n=(uint32_t)(count-done<s->batch_plan.tokens?count-done:s->batch_plan.tokens);
        buffer **b=s->batch;
        if(atomic_load_explicit(&s->cancelled,memory_order_acquire)) {
            status=fail(e,LIE_CANCELLED,"GLM session cancelled before batched suffix admission");break;
        }
        if(prime_predictor && s->mtp_pending_valid) {
            status=lie_glm53_gpu_write(s->gpu,b[GB_TOKENS],
                &s->mtp_pending_token,sizeof(s->mtp_pending_token),e);
            if(status==LIE_OK)status=lie_glm53_gpu_copy(s->gpu,b[GB_HC1],
                s->mtp_pending_hidden,4096*sizeof(float),e);
            if(status==LIE_OK)status=lie_glm53_gpu_scope_begin(s->gpu,e);
            int pending_scope=status==LIE_OK;
            if(status==LIE_OK)status=lie_glm53_session_mtp_prime_batch(s,s->mtp_position,1,e);
            if(pending_scope) {
                lie_status drained=lie_glm53_gpu_scope_end(s->gpu,
                    status==LIE_OK?e:NULL);
                if(status==LIE_OK)status=drained;
            }
            if(status!=LIE_OK)break;
            ++s->mtp_position;
            s->mtp_pending_valid=0;
        }
        status=lie_gguf_payload_check_identity(s->payload,e);
        if(status==LIE_OK)status=lie_glm53_gpu_write(s->gpu,b[GB_TOKENS],tokens+done,(size_t)n*4,e);
        if(status==LIE_OK)status=lie_glm53_gpu_write(s->gpu,b[GB_FAULT],&fault,4,e);
        if(status==LIE_OK)status=lie_glm53_gpu_scope_begin(s->gpu,e);
        int scope=status==LIE_OK;
        if(status==LIE_OK)status=lie_glm53_gpu_embedding_batch(s->gpu,b[GB_COLLAPSED],
            s->global[LIE_GLM53_TOKEN_EMBD],b[GB_TOKENS],n,e);
        if(status==LIE_OK)status=lie_glm53_gpu_hc_batch(s->gpu,GLM_HC_REPEAT_BATCH,
            b[GB_HC0],b[GB_COLLAPSED],NULL,NULL,n,e);
        for(unsigned layer=0;status==LIE_OK && layer<LIE_GLM53_TRUNK;++layer) {
#if LIE_GLM53_BATCH_FLAT_HC2_ALIAS
            /* HC0/HC2 exchange roles after each layer. Keep the dead HC2
             * destination as the temporary flat RMS buffer for this layer. */
            lie_glm53_batch_bind_flat((void **)b);
#endif
            if(atomic_load_explicit(&s->cancelled,memory_order_acquire)) {
                status=fail(e,LIE_CANCELLED,"GLM session cancelled during batched layer graph");break;
            }
            status=batch_hc_pre(s,layer,b[GB_HC0],0,n,e);
            const int capture_state_history=mtp_position_ids!=NULL;
            if(status==LIE_OK)status=layer%4==3?
                batch_dsa(s,layer,position,n,capture_state_history,e):
                batch_kda(s,layer,n,capture_state_history,e);
            int fused_attention_ffn=0;
#if LIE_GLM53_HC_APPLY_FUSED_PREFILL
            const lie_glm53_hc_plan ffn_hc=lie_glm53_hc_plan_make(
                (lie_glm53_hc_request){.ffn=true,.tokens=n,
                    .fused_prefill=LIE_GLM53_HC_FUSED_PREFILL,
                    .apply_fused_prefill=LIE_GLM53_HC_APPLY_FUSED_PREFILL});
            if(status==LIE_OK && ffn_hc.apply_fused_prefill) {
                status=lie_glm53_gpu_hc_apply_fused_prefill(s->gpu,b[GB_NORM],b[GB_SPLIT],
                    b[GB_HC0],b[GB_ATTN],
                    s->weights[layer][ffn_hc.fn],
                    s->weights[layer][ffn_hc.scale],
                    s->weights[layer][ffn_hc.base],
                    s->weights[layer][ffn_hc.norm],n,e);
                fused_attention_ffn=status==LIE_OK;
            }
#endif
            if(status==LIE_OK && !fused_attention_ffn)
                status=lie_glm53_gpu_hc_batch(s->gpu,GLM_HC_EXPAND_BATCH,
                b[GB_HC1],b[GB_ATTN],b[GB_HC0],b[GB_SPLIT],n,e);
            if(status==LIE_OK && !fused_attention_ffn)
                status=batch_hc_pre(s,layer,b[GB_HC1],1,n,e);
            if(status==LIE_OK)status=batch_ffn(s,layer,n,e);
            if(status==LIE_OK)status=lie_glm53_gpu_hc_batch(s->gpu,GLM_HC_EXPAND_BATCH,
                b[GB_HC2],b[GB_FFN],b[GB_HC1],b[GB_SPLIT],n,e);
            if(status==LIE_OK) {buffer *swap=b[GB_HC0];b[GB_HC0]=b[GB_HC2];b[GB_HC2]=swap;}
            if(status!=LIE_OK && e) {
                char detail[sizeof(e->message)];memcpy(detail,e->message,sizeof(detail));detail[sizeof(detail)-1]=0;
                snprintf(e->message,sizeof(e->message),"GLM batch layer %u: %.210s",layer,detail);
            }
        }
        int last=done+n==count;
        if(status==LIE_OK && last && !capture_mtp)
            status=lie_glm53_gpu_hc_batch(s->gpu,GLM_HC_LAST_MEAN,
                s->collapsed,b[GB_HC0],NULL,NULL,n,e);
        if(status==LIE_OK && last && !capture_mtp)
            status=lie_glm53_gpu_rms(s->gpu,s->norm,s->collapsed,
                s->global[LIE_GLM53_OUTPUT_NORM],4096,1e-5f,e);
        if(status==LIE_OK && last && !capture_mtp)
            status=lie_glm53_session_matrix(s,LIE_GLM53_GLOBAL_LAYER,LIE_GLM53_OUTPUT,
                s->logits,s->norm,0,e);
        if(status==LIE_OK && prime_predictor)
            status=lie_glm53_gpu_hc_batch(s->gpu,GLM_HC_MEAN_BATCH,
                b[GB_COLLAPSED],b[GB_HC0],NULL,NULL,n,e);
        if(status==LIE_OK && prime_predictor)
            status=lie_glm53_gpu_rms_batch(s->gpu,b[GB_NORM],b[GB_COLLAPSED],
                s->global[LIE_GLM53_OUTPUT_NORM],4096,n,e);
        if(status==LIE_OK && prime_predictor)
            status=lie_glm53_gpu_round_half(s->gpu,b[GB_NORM],n*4096,e);
        if(status==LIE_OK && prime_predictor)
            status=lie_glm53_gpu_shift_hidden(s->gpu,b[GB_HC1],b[GB_NORM],
                s->mtp_carry,s->mtp_pending_hidden,4096,n,e);
        const uint32_t prime_count=last && n?n-1:n;
        if(status==LIE_OK && prime_predictor && prime_count)
            status=lie_glm53_session_mtp_prime_batch(s,s->mtp_position,prime_count,e);
        if(status==LIE_OK && prime_predictor) {
            s->mtp_position+=prime_count;
            s->mtp_pending_valid=last;
            if(last)s->mtp_pending_token=tokens[done+n-1];
        }
        if(status==LIE_OK && last && capture_mtp)
            status=lie_glm53_gpu_hc_batch(s->gpu,GLM_HC_MEAN_BATCH,
                b[GB_COLLAPSED],b[GB_HC0],NULL,NULL,n,e);
        if(status==LIE_OK && last && capture_mtp)
            status=lie_glm53_gpu_rms_batch(s->gpu,b[GB_NORM],b[GB_COLLAPSED],
                s->global[LIE_GLM53_OUTPUT_NORM],4096,n,e);
        if(status==LIE_OK && last && capture_mtp)
            status=lie_glm53_gpu_copy(s->gpu,s->mtp_hidden,b[GB_NORM],
                (size_t)n*4096*sizeof(float),e);
        if(status==LIE_OK && last && capture_mtp) {
            const lie_gguf_tensor *output=lie_glm53_weight(s->model,
                LIE_GLM53_GLOBAL_LAYER,LIE_GLM53_OUTPUT);
            if(!output || output->rank!=2 || output->type!=8 ||
               output->ne[0]!=4096 || output->ne[1]!=154880)
                status=fail(e,LIE_BACKEND_FAILED,"Unexpected GLM shared output-head geometry");
#if LIE_GLM53_MTP_VERIFY_BATCH_HEAD
            /* The verification rows already occupy contiguous token-major
             * storage. One existing Q8 batch projection packs them together;
             * the single-row control retains its selected decode GEMV. */
            if(status==LIE_OK && n>1)
                status=batch_matrix(s,LIE_GLM53_GLOBAL_LAYER,LIE_GLM53_OUTPUT,
                    s->mtp_logits,s->mtp_hidden,n,0,0,NULL,e);
            else
#endif
            for(uint32_t i=0;status==LIE_OK && i<n;++i)
                status=lie_glm53_session_matrix(s,LIE_GLM53_GLOBAL_LAYER,LIE_GLM53_OUTPUT,
                    s->mtp_logits_rows[i],s->mtp_hidden_rows[i],0,e);
        }
        if(status==LIE_OK && last && mtp_position_ids)
            status=lie_glm53_gpu_argmax(s->gpu,s->mtp_argmax,s->mtp_logits,
                154880,n,e);
        if(status==LIE_OK && last && capture_mtp)
            status=lie_glm53_gpu_round_half(s->gpu,s->mtp_hidden,n*4096,e);
        if(scope) {
            lie_status drained=lie_glm53_gpu_scope_end(s->gpu,status==LIE_OK?e:NULL);
            if(status==LIE_OK)status=drained;
        }
        if(status==LIE_OK)status=lie_glm53_gpu_read(s->gpu,b[GB_FAULT],&fault,4,e);
        if(status==LIE_OK && fault)status=fail(e,LIE_BACKEND_FAILED,"Invalid batched GLM expert selection");
        if(status==LIE_OK && last && capture_mtp) {
            if(mtp_position_ids) {
                int32_t reduced[LIE_GLM53_MTP_MAX_DRAFT*2];
                status=lie_glm53_gpu_read(s->gpu,s->mtp_argmax,reduced,
                    n*2*sizeof(int32_t),e);
                for(uint32_t i=0;status==LIE_OK && i<n;++i) {
                    if(reduced[2*i+1] || reduced[2*i]<0 || reduced[2*i]>=154880)
                        status=fail(e,LIE_BACKEND_FAILED,"Invalid or non-finite GLM MTP target logits");
                    else mtp_position_ids[i]=reduced[2*i];
                }
            } else {
                status=lie_glm53_gpu_read(s->gpu,s->mtp_logits,s->pending_mtp_logits,
                    n*154880*sizeof(float),e);
            }
            if(status==LIE_OK)status=lie_glm53_gpu_read(s->gpu,s->mtp_hidden,
                s->pending_mtp_hidden,n*4096*sizeof(float),e);
            if(status==LIE_OK && logits)memcpy(s->pending_logits,
                s->pending_mtp_logits+(size_t)(n-1)*154880,154880*sizeof(float));
        } else if(status==LIE_OK && last) {
            status=lie_glm53_gpu_read(s->gpu,s->logits,
                s->pending_logits,154880*sizeof(float),e);
        }
        if(status==LIE_OK && atomic_load_explicit(&s->cancelled,memory_order_acquire))
            status=fail(e,LIE_CANCELLED,"GLM session cancelled before completed prefill publication");
        if(status==LIE_OK) {done+=n;position+=n;}
    }
    if(status==LIE_OK)for(unsigned i=0;i<154880;++i)if(!isfinite(s->pending_logits[i])) {
        status=fail(e,LIE_BACKEND_FAILED,"Non-finite batched GLM logits");break;
    }
    if(status==LIE_OK && capture_mtp) {
        for(size_t i=0;mtp_position_logits && i<count*154880;++i)if(!isfinite(s->pending_mtp_logits[i])) {
            status=fail(e,LIE_BACKEND_FAILED,"Non-finite per-position GLM target logits");break;
        }
        for(size_t i=0;status==LIE_OK && i<count*4096;++i)
            if(!isfinite(s->pending_mtp_hidden[i])) {
                status=fail(e,LIE_BACKEND_FAILED,"Non-finite GLM target hidden state");break;
            }
    }
    if(status==LIE_OK)status=lie_gguf_payload_check_identity(s->payload,e);
    if(status==LIE_OK && atomic_load_explicit(&s->cancelled,memory_order_acquire))
        status=fail(e,LIE_CANCELLED,"GLM session cancelled before completed prefill publication");
    if(status!=LIE_OK) {s->failed=1;return status;}
    if(logits && logits!=s->pending_logits)memcpy(logits,s->pending_logits,154880*sizeof(float));
    if(capture_mtp && mtp_position_logits) {
        memcpy(mtp_position_logits,s->pending_mtp_logits,count*154880*sizeof(float));
    }
    if(capture_mtp) {
        memcpy(mtp_target_hidden,s->pending_mtp_hidden,count*4096*sizeof(float));
    }
    s->position=position;
    return LIE_OK;
}
#endif /* LIE_GLM53_BATCH_PREFILL */
