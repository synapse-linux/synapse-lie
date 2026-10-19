/* SPDX-License-Identifier: MIT */
#define _XOPEN_SOURCE 700
#include "lie/glm53_session.h"
#include "gpu_internal.h"
#include "matrix_plan.h"
#include "session_internal.h"
#include "session_ops.h"
#include "phase_policy.h"
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define DO(call) do {lie_status result=(call);if(result!=LIE_OK)return result;} while(0)
static lie_status hc_pre(lie_glm53_session *s,unsigned layer,buffer *residual,int ffn,lie_error *e) {
    const lie_glm53_hc_plan plan=lie_glm53_hc_plan_make(
        (lie_glm53_hc_request){.decode=s->phase==LIE_GLM53_DECODE,
            .ffn=ffn!=0,.tokens=1,
            .fused_decode=LIE_GLM53_HC_FUSED_DECODE,
            .split_collapse_decode=LIE_GLM53_HC_SPLIT_COLLAPSE_DECODE});
#if LIE_GLM53_HC_FUSED_DECODE
    if(plan.mode==GLM53_HC_FUSED_DECODE) {
        if(!s->matrix_catalog.valid[plan.fn] ||
           s->matrix_catalog.plans[1][plan.fn].variant!=GLM53_MATRIX_HC_DECODE)
            return fail(e,LIE_BACKEND_FAILED,"Unexpected Flash fused mHC decode binding");
        lie_status launched=lie_glm53_gpu_hc_fused_decode(s->gpu,s->collapsed,s->split,
            s->qwen_scratch,residual,
            s->weights[layer][plan.fn],
            s->weights[layer][plan.scale],
            s->weights[layer][plan.base],e);
        DO(observed_matrix(s,plan.fn,GLM53_MATRIX_HC_DECODE,launched));
        return lie_glm53_gpu_rms(s->gpu,s->norm,s->collapsed,
            s->weights[layer][plan.norm],4096,1e-5f,e);
    }
#endif
    DO(lie_glm53_gpu_rms(s->gpu,s->flat,residual,NULL,16384,1e-5f,e));
    DO(lie_glm53_session_matrix(s,layer,plan.fn,s->mix,s->flat,0,e));
#if LIE_GLM53_HC_SPLIT_COLLAPSE_DECODE
    if(plan.mode==GLM53_HC_SPLIT_COLLAPSE_DECODE) {
        DO(lie_glm53_gpu_hc_split_collapse_decode(s->gpu,s->collapsed,s->split,
            residual,s->mix,s->weights[layer][plan.scale],
            s->weights[layer][plan.base],e));
        return lie_glm53_gpu_rms(s->gpu,s->norm,s->collapsed,
            s->weights[layer][plan.norm],4096,1e-5f,e);
    }
#endif
    DO(lie_glm53_gpu_hc_split(s->gpu,s->split,s->mix,s->weights[layer][plan.scale],s->weights[layer][plan.base],e));
    DO(lie_glm53_gpu_hc_collapse(s->gpu,s->collapsed,residual,s->split,4096,0,e));
    return lie_glm53_gpu_rms(s->gpu,s->norm,s->collapsed,s->weights[layer][plan.norm],4096,1e-5f,e);
}
static lie_status kda(lie_glm53_session *s,unsigned layer,lie_error *e) {
#if LIE_GLM53_KDA_QKV_DECODE_GROUP && LIE_GLM53_QWEN_PROJECTIONS_DECODE
    int qkv_grouped=0;
    if(s->phase==LIE_GLM53_DECODE) {
        const lie_glm53_role roles[]={LIE_GLM53_KDA_Q,LIE_GLM53_KDA_K,LIE_GLM53_KDA_V};
        buffer *outputs[]={s->q,s->k,s->v};
        lie_glm53_qwen_projection p[3];
        qkv_grouped=s->matrix_catalog.kda_qkv_grouped;
        for(unsigned i=0;qkv_grouped && i<3;++i) {
            const lie_glm53_matrix_plan *plan=&s->matrix_catalog.plans[1][roles[i]];
            p[i]=(lie_glm53_qwen_projection){outputs[i],
                s->weights[layer][roles[i]],plan->gguf_type,plan->m,1,0,1};
        }
        if(qkv_grouped) {
            lie_status launched=lie_glm53_gpu_qwen_matvecs_decode(s->gpu,
                s->qwen_scratch,s->norm,4096,p,3,e);
            if(launched==LIE_OK) {
                lie_glm53_dispatch_observe_kda_group(s->dispatch_observer);
                for(unsigned i=0;i<3;++i)
                    observed_matrix(s,roles[i],GLM53_MATRIX_KDA_QKV_GROUP,launched);
            }
            DO(launched);
        }
    }
    if(!qkv_grouped) {
        DO(lie_glm53_session_matrix_pair(s,layer,LIE_GLM53_KDA_Q,LIE_GLM53_KDA_K,s->q,s->k,s->norm,0,e));
        DO(lie_glm53_session_matrix(s,layer,LIE_GLM53_KDA_V,s->v,s->norm,0,e));
    }
#else
    DO(lie_glm53_session_matrix_pair(s,layer,LIE_GLM53_KDA_Q,LIE_GLM53_KDA_K,s->q,s->k,s->norm,0,e));
    DO(lie_glm53_session_matrix(s,layer,LIE_GLM53_KDA_V,s->v,s->norm,0,e));
#endif
#if LIE_GLM53_KYOJIN_KDA_DECODE_GROUP
    const bool grouped=s->phase==LIE_GLM53_DECODE &&
        s->kda_lowrank_grouped[layer];
    if(grouped) {
        const lie_glm53_qwen_projection p[3]={
            {s->lowrank,s->weights[layer][LIE_GLM53_KDA_F_A],GLM53_GGUF_Q8_0,128,1,0,1},
            {s->beta,s->weights[layer][LIE_GLM53_KDA_BETA],GLM53_GGUF_Q8_0,64,1,0,1},
            {s->lowrank_gate,s->weights[layer][LIE_GLM53_KDA_G_A],GLM53_GGUF_Q8_0,128,1,0,1}};
        lie_status launched=lie_glm53_gpu_qwen_matvecs_decode(s->gpu,s->qwen_scratch,
            s->norm,4096,p,3,e);
        if(launched==LIE_OK) {
            observed_matrix(s,LIE_GLM53_KDA_F_A,
                GLM53_LAUNCH_KDA_LOWRANK_GROUP,launched);
            observed_matrix(s,LIE_GLM53_KDA_BETA,
                GLM53_LAUNCH_KDA_LOWRANK_GROUP,launched);
            observed_matrix(s,LIE_GLM53_KDA_G_A,
                GLM53_LAUNCH_KDA_LOWRANK_GROUP,launched);
        }
        DO(launched);
    }
    if(grouped) {
        DO(lie_glm53_session_matrix(s,layer,LIE_GLM53_KDA_F_B,s->gate,s->lowrank,0,e));
        DO(lie_glm53_session_matrix(s,layer,LIE_GLM53_KDA_G_B,s->out_gate,s->lowrank_gate,0,e));
    } else {
        DO(lie_glm53_session_matrix(s,layer,LIE_GLM53_KDA_F_A,s->lowrank,s->norm,0,e));
        DO(lie_glm53_session_matrix(s,layer,LIE_GLM53_KDA_F_B,s->gate,s->lowrank,0,e));
        DO(lie_glm53_session_matrix(s,layer,LIE_GLM53_KDA_BETA,s->beta,s->norm,0,e));
        DO(lie_glm53_session_matrix(s,layer,LIE_GLM53_KDA_G_A,s->lowrank,s->norm,0,e));
        DO(lie_glm53_session_matrix(s,layer,LIE_GLM53_KDA_G_B,s->out_gate,s->lowrank,0,e));
    }
#else
    DO(lie_glm53_session_matrix(s,layer,LIE_GLM53_KDA_F_A,s->lowrank,s->norm,0,e));DO(lie_glm53_session_matrix(s,layer,LIE_GLM53_KDA_F_B,s->gate,s->lowrank,0,e));
    DO(lie_glm53_session_matrix(s,layer,LIE_GLM53_KDA_BETA,s->beta,s->norm,0,e));
    DO(lie_glm53_session_matrix(s,layer,LIE_GLM53_KDA_G_A,s->lowrank,s->norm,0,e));DO(lie_glm53_session_matrix(s,layer,LIE_GLM53_KDA_G_B,s->out_gate,s->lowrank,0,e));
#endif
    buffer *inputs[GLM_KDA_BUFFERS]={s->kda_out,s->conv[layer],s->recurrent[layer],s->q,s->k,s->v,s->gate,s->beta,s->out_gate,
        s->weights[layer][LIE_GLM53_KDA_Q_CONV],s->weights[layer][LIE_GLM53_KDA_K_CONV],s->weights[layer][LIE_GLM53_KDA_V_CONV],s->weights[layer][LIE_GLM53_KDA_A_LOG],s->weights[layer][LIE_GLM53_KDA_DT_BIAS],s->weights[layer][LIE_GLM53_KDA_O_NORM]};
    DO(lie_glm53_gpu_kda(s->gpu,inputs,64,e));
    return lie_glm53_session_matrix(s,layer,LIE_GLM53_KDA_OUTPUT,s->attention,s->kda_out,0,e);
}
lie_status lie_glm53_session_dsa_state(lie_glm53_session *s,unsigned layer,
    buffer *latent,buffer *pool,buffer *tail,uint32_t position,lie_error *e) {
    const lie_glm53_dsa_route route=lie_glm53_dsa_route_make(
        (lie_glm53_dsa_request){.position=position,.tokens=1,
            .decode=s->phase==LIE_GLM53_DECODE,
            .optimized_decode=LIE_GLM53_BATCH_PREFILL && s->phase==LIE_GLM53_DECODE,
            .split_decode=LIE_GLM53_DSA_DECODE_SPLIT});
    DO(lie_glm53_session_matrix(s,layer,LIE_GLM53_ATTN_Q_A,s->q_rank,s->norm,0,e));
    DO(lie_glm53_gpu_rms(s->gpu,s->q_rank_norm,s->q_rank,s->weights[layer][LIE_GLM53_ATTN_Q_A_NORM],1536,1e-5f,e));
    DO(lie_glm53_session_matrix(s,layer,LIE_GLM53_ATTN_Q_B,s->dsa_q,s->q_rank_norm,0,e));
    DO(lie_glm53_session_matrix(s,layer,LIE_GLM53_ATTN_KV_A_MQA,s->kv,s->norm,0,e));
    DO(lie_glm53_gpu_rms(s->gpu,s->kv_norm,s->kv,s->weights[layer][LIE_GLM53_ATTN_KV_A_NORM],512,1e-5f,e));
    DO(lie_glm53_gpu_store_latent(s->gpu,latent,s->kv_norm,position,s->context,e));
    DO(lie_glm53_session_matrix(s,layer,LIE_GLM53_INDEXER_ATTN_K,s->index_raw,s->norm,0,e));DO(lie_glm53_session_matrix(s,layer,LIE_GLM53_INDEXER_POOL_GATE,s->index_gate,s->norm,0,e));
    DO(lie_glm53_gpu_pool(s->gpu,pool,tail,s->index_raw,s->index_gate,s->weights[layer][LIE_GLM53_INDEXER_K_NORM],s->weights[layer][LIE_GLM53_INDEXER_K_NORM_BIAS],s->weights[layer][LIE_GLM53_INDEXER_POOL_APE],position,s->context,e));
    if(route.project_index) {DO(lie_glm53_session_matrix(s,layer,LIE_GLM53_INDEXER_ATTN_Q_B,s->index_q,s->q_rank_norm,0,e));DO(lie_glm53_session_matrix(s,layer,LIE_GLM53_INDEXER_PROJ,s->index_weights,s->norm,0,e));}
#if LIE_GLM53_BATCH_PREFILL
    if(route.decode_index)
        DO(lie_glm53_gpu_index_decode(s->gpu,s->selected,s->scores,pool,s->index_q,s->index_weights,position+1,s->context,e));
    else
#endif
    DO(lie_glm53_gpu_index(s->gpu,s->selected,s->scores,pool,s->index_q,s->index_weights,position+1,s->context,e));
#if LIE_GLM53_BATCH_PREFILL
    if(route.decode_heads)DO(lie_glm53_session_decode_heads(s,layer,LIE_GLM53_ATTN_K_B,s->q_low,s->dsa_q,e));
    else
#endif
    DO(lie_glm53_gpu_project_heads(s->gpu,s->q_low,s->weights[layer][LIE_GLM53_ATTN_K_B],8,256,512,64,s->dsa_q,e));
#if LIE_GLM53_DSA_DECODE_SPLIT
    if(route.attention==GLM53_DSA_SPLIT_DECODE) {
        DO(lie_glm53_gpu_latent_attention_split(s->gpu,s->attended,s->q_low,
            latent,s->selected,s->dsa_decode_scratch,position+1,
            s->context,e));
    } else
#endif
        DO(lie_glm53_gpu_latent_attention(s->gpu,s->attended,s->q_low,
            latent,s->selected,position+1,s->context,e));
#if LIE_GLM53_BATCH_PREFILL
    if(route.decode_heads)DO(lie_glm53_session_decode_heads(s,layer,LIE_GLM53_ATTN_V_B,s->heads,s->attended,e));
    else
#endif
    DO(lie_glm53_gpu_project_heads(s->gpu,s->heads,s->weights[layer][LIE_GLM53_ATTN_V_B],8,512,256,64,s->attended,e));
    return lie_glm53_session_matrix(s,layer,LIE_GLM53_ATTN_OUTPUT,s->attention,s->heads,0,e);
}
static lie_status dsa(lie_glm53_session *s,unsigned layer,lie_error *e) {
    return lie_glm53_session_dsa_state(s,layer,s->latent[layer],s->pool[layer],s->tail[layer],
        s->position,e);
}
lie_status lie_glm53_session_feed_forward(lie_glm53_session *s,unsigned layer,lie_error *e) {
    const lie_glm53_ffn_mode mode=lie_glm53_ffn_route_make(
        (lie_glm53_ffn_request){.layer=layer,
            .decode=s->phase==LIE_GLM53_DECODE,
            .fused_decode=LIE_GLM53_BATCH_PREFILL && LIE_GLM53_FUSED_DECODE &&
                LIE_GLM53_QWEN_PROJECTIONS_DECODE && LIE_GLM53_GPU_SCOPES_DECODE});
    if(mode==GLM53_FFN_DENSE) {
        DO(lie_glm53_session_matrix_pair(s,layer,LIE_GLM53_FFN_GATE,LIE_GLM53_FFN_UP,s->ff_gate,s->ff_up,s->norm,0,e));
        DO(lie_glm53_gpu_swiglu(s->gpu,s->ff_mid,s->ff_gate,s->ff_up,12288,10,e));
        return lie_glm53_session_matrix(s,layer,LIE_GLM53_FFN_DOWN,s->ffn,s->ff_mid,0,e);
    }
    DO(lie_glm53_session_matrix_pair(s,layer,LIE_GLM53_FFN_GATE_SHEXP,LIE_GLM53_FFN_UP_SHEXP,s->ff_gate,s->ff_up,s->norm,0,e));
    DO(lie_glm53_gpu_swiglu(s->gpu,s->ff_mid,s->ff_gate,s->ff_up,2048,10,e));DO(lie_glm53_session_matrix(s,layer,LIE_GLM53_FFN_DOWN_SHEXP,s->ff_shared,s->ff_mid,0,e));
    DO(lie_glm53_session_matrix(s,layer,LIE_GLM53_FFN_GATE_INP,s->route_logits,s->norm,0,e));
    DO(lie_glm53_gpu_route(s->gpu,s->route_ids,s->route_weights,s->route_logits,s->weights[layer][LIE_GLM53_EXP_PROBS_B_BIAS],e));
#if LIE_GLM53_BATCH_PREFILL
#if LIE_GLM53_FUSED_DECODE && LIE_GLM53_QWEN_PROJECTIONS_DECODE && LIE_GLM53_GPU_SCOPES_DECODE
    if(mode==GLM53_FFN_ROUTED_FUSED_DECODE)
        return lie_glm53_session_decode_experts(s,layer,e);
#endif
#endif
    int32_t ids[8];float weights[8];
    DO(lie_glm53_gpu_read(s->gpu,s->route_ids,ids,sizeof(ids),e));DO(lie_glm53_gpu_read(s->gpu,s->route_weights,weights,sizeof(weights),e));
    for(unsigned slot=0;slot<8;++slot) {
        if(ids[slot]<0 || ids[slot]>=288 || !isfinite(weights[slot]))return fail(e,LIE_BACKEND_FAILED,"Invalid GLM expert selection");
        DO(lie_glm53_session_matrix_pair(s,layer,LIE_GLM53_FFN_GATE_EXPS,LIE_GLM53_FFN_UP_EXPS,s->ff_gate,s->ff_up,s->norm,(unsigned)ids[slot],e));
        DO(lie_glm53_gpu_swiglu(s->gpu,s->ff_mid,s->ff_gate,s->ff_up,2048,10,e));DO(lie_glm53_session_matrix(s,layer,LIE_GLM53_FFN_DOWN_EXPS,s->ff_expert,s->ff_mid,(unsigned)ids[slot],e));
        DO(lie_glm53_gpu_add(s->gpu,s->ffn,slot?s->ffn:s->zero,s->ff_expert,4096,weights[slot],e));
    }
    return lie_glm53_gpu_add(s->gpu,s->ffn,s->ffn,s->ff_shared,4096,1,e);
}
#undef DO
uint32_t lie_glm53_session_position(const lie_glm53_session *s) {return s?s->position:0;}
void lie_glm53_session_cancel(lie_glm53_session *s) {if(s)atomic_store_explicit(&s->cancelled,1,memory_order_release);}
static lie_status step_token(lie_glm53_session *s,lie_glm53_phase phase,
    int32_t token,float *logits,size_t capacity,int need_logits,
    int32_t *greedy_token_out,lie_error *e) {
    if(!s || (need_logits && !logits && !greedy_token_out) ||
       (logits && greedy_token_out) || token<0 || token>=154880)
        return fail(e,LIE_INVALID,"Invalid GLM token or logits output");
    if(!pthread_equal(s->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Wrong GLM session calling thread");
    if(phase!=LIE_GLM53_PREFILL && phase!=LIE_GLM53_DECODE)return fail(e,LIE_INVALID,"Invalid GLM execution phase");
    if(s->failed)return fail(e,LIE_BACKEND_FAILED,"GLM session is poisoned");
#if LIE_GLM53_BATCH_PREFILL
    if(s->mtp_checkpoint_active)return fail(e,LIE_INVALID,"GLM MTP accepted-prefix decision is pending");
#endif
    if(s->mtp_predictor_checkpoint_active)
        return fail(e,LIE_INVALID,"GLM MTP predictor draft transaction is active");
    if(need_logits && logits && capacity<154880)return fail(e,LIE_BUFFER_SMALL,"GLM logits buffer is too small");
    if(s->position>=s->context)return fail(e,LIE_RESOURCE_LIMIT,"GLM context is full");
    if(atomic_load_explicit(&s->cancelled,memory_order_acquire))return fail(e,LIE_CANCELLED,"GLM session cancelled");
    s->phase=phase;
    int deferred_decode=0;
#if LIE_GLM53_BATCH_PREFILL
    deferred_decode=phase==LIE_GLM53_DECODE;
#endif
    const int use_scope=lie_glm53_feature_for_phase(phase==LIE_GLM53_DECODE,
        LIE_GLM53_GPU_SCOPES_PREFILL,LIE_GLM53_GPU_SCOPES_DECODE);
    lie_status status=use_scope?lie_glm53_gpu_scope_begin(s->gpu,e):LIE_OK;
    int submitted_scope=use_scope && status==LIE_OK;
    int32_t greedy_reduced[2]={-1,1};
#if LIE_GLM53_BATCH_PREFILL
    uint32_t fault=0;
#endif
    if(status==LIE_OK)status=lie_gguf_payload_check_identity(s->payload,e);
#if LIE_GLM53_BATCH_PREFILL
    if(status==LIE_OK && deferred_decode)
        status=lie_glm53_gpu_copy(s->gpu,s->batch[GB_FAULT],s->zero,4,e);
#endif
    if(status==LIE_OK)status=lie_glm53_gpu_embedding(s->gpu,s->collapsed,s->global[LIE_GLM53_TOKEN_EMBD],8,4096,154880,(uint32_t)token,e);
    if(status==LIE_OK)status=lie_glm53_gpu_hc_repeat(s->gpu,s->hc[0],s->collapsed,4096,e);
    for(unsigned layer=0;status==LIE_OK && layer<LIE_GLM53_TRUNK;++layer) {
        if(atomic_load_explicit(&s->cancelled,memory_order_acquire)) {status=fail(e,LIE_CANCELLED,"GLM session cancelled during layer graph");break;}
        status=hc_pre(s,layer,s->hc[0],0,e);
        if(status==LIE_OK)status=layer%4==3?dsa(s,layer,e):kda(s,layer,e);
        if(status==LIE_OK)status=lie_glm53_gpu_hc_expand(s->gpu,s->hc[1],s->attention,s->hc[0],s->split,4096,e);
        if(status==LIE_OK)status=hc_pre(s,layer,s->hc[1],1,e);
        if(status==LIE_OK)status=lie_glm53_session_feed_forward(s,layer,e);
        if(status==LIE_OK)status=lie_glm53_gpu_hc_expand(s->gpu,s->hc[2],s->ffn,s->hc[1],s->split,4096,e);
        if(status==LIE_OK) {buffer *temporary=s->hc[0];s->hc[0]=s->hc[2];s->hc[2]=temporary;}
        if(status!=LIE_OK && e) {
            char detail[sizeof(e->message)];memcpy(detail,e->message,sizeof(detail));detail[sizeof(detail)-1]=0;
            snprintf(e->message,sizeof(e->message),"GLM layer %u: %.220s",layer,detail);
        }
    }
    if(status==LIE_OK && need_logits)status=lie_glm53_gpu_hc_collapse(s->gpu,s->collapsed,s->hc[0],NULL,4096,1,e);
    if(status==LIE_OK && need_logits)status=lie_glm53_gpu_rms(s->gpu,s->norm,s->collapsed,s->global[LIE_GLM53_OUTPUT_NORM],4096,1e-5f,e);
    if(status==LIE_OK && need_logits)status=lie_glm53_session_matrix(s,LIE_GLM53_GLOBAL_LAYER,LIE_GLM53_OUTPUT,s->logits,s->norm,0,e);
    if(status==LIE_OK && greedy_token_out)status=lie_glm53_gpu_argmax(s->gpu,
        s->step_argmax,s->logits,154880,1,e);
#if LIE_GLM53_BATCH_PREFILL
    if(status==LIE_OK && deferred_decode && submitted_scope && greedy_token_out)
        status=lie_glm53_gpu_read_deferred(s->gpu,s->batch[GB_FAULT],
            &fault,sizeof(fault),e);
#endif
    if(status==LIE_OK && greedy_token_out && submitted_scope)
        status=lie_glm53_gpu_read_deferred(s->gpu,s->step_argmax,
            greedy_reduced,sizeof(greedy_reduced),e);
    if(status==LIE_OK && need_logits && logits && !deferred_decode &&
       !greedy_token_out)
        status=lie_glm53_gpu_read(s->gpu,s->logits,logits,154880*4,e);
    if(status==LIE_OK && need_logits && logits && !deferred_decode &&
       !greedy_token_out)for(unsigned i=0;i<154880;++i)if(!isfinite(logits[i])) {
        status=fail(e,LIE_BACKEND_FAILED,"Non-finite GLM logits");break;
    }
    if(submitted_scope) {
        lie_status drained=lie_glm53_gpu_scope_end(s->gpu,status==LIE_OK?e:NULL);
        if(status==LIE_OK)status=drained;
    }
#if LIE_GLM53_BATCH_PREFILL
    if(status==LIE_OK && deferred_decode) {
        if(!submitted_scope || !greedy_token_out)
            status=lie_glm53_gpu_read(s->gpu,s->batch[GB_FAULT],
                &fault,sizeof(fault),e);
        if(status==LIE_OK && fault)status=fail(e,LIE_BACKEND_FAILED,"Invalid GLM expert selection");
        if(status==LIE_OK && need_logits && logits && !greedy_token_out)
            status=lie_glm53_gpu_read(s->gpu,s->logits,s->pending_logits,154880*4,e);
        if(status==LIE_OK && need_logits && logits && !greedy_token_out)for(unsigned i=0;i<154880;++i)
            if(!isfinite(s->pending_logits[i])) {
                status=fail(e,LIE_BACKEND_FAILED,"Non-finite GLM logits");break;
            }
        if(status==LIE_OK)status=lie_gguf_payload_check_identity(s->payload,e);
        if(status==LIE_OK && atomic_load_explicit(&s->cancelled,memory_order_acquire))
            status=fail(e,LIE_CANCELLED,"GLM session cancelled before decode publication");
        if(status==LIE_OK && need_logits && logits && !greedy_token_out)
            memcpy(logits,s->pending_logits,154880*4);
    }
#endif
    if(status==LIE_OK && greedy_token_out && !submitted_scope)
        status=lie_glm53_gpu_read(s->gpu,s->step_argmax,greedy_reduced,
            sizeof(greedy_reduced),e);
    if(status==LIE_OK && greedy_token_out &&
       (greedy_reduced[1] || greedy_reduced[0]<0 || greedy_reduced[0]>=154880))
        status=fail(e,LIE_BACKEND_FAILED,"Invalid or non-finite GLM greedy logits");
    if(status==LIE_OK && greedy_token_out) {
        status=lie_gguf_payload_check_identity(s->payload,e);
        if(status==LIE_OK && atomic_load_explicit(&s->cancelled,memory_order_acquire))
            status=fail(e,LIE_CANCELLED,"GLM session cancelled before greedy publication");
    }
    if(status==LIE_OK) {
        if(greedy_token_out){*greedy_token_out=greedy_reduced[0];s->last_logits_device_only=1;}
        else s->last_logits_device_only=0;
        ++s->position;
    } else s->failed=1;
    return status;
}
lie_status lie_glm53_session_step_phase(lie_glm53_session *s,lie_glm53_phase phase,
    int32_t token,float *logits,size_t capacity,lie_error *e) {
    return step_token(s,phase,token,logits,capacity,1,NULL,e);
}
lie_status lie_glm53_session_step_greedy(lie_glm53_session *s,
    lie_glm53_phase phase,int32_t token,int32_t *next_token,lie_error *e) {
#if !LIE_GLM53_GREEDY_DECODE
    (void)s;(void)phase;(void)token;(void)next_token;
    return fail(e,LIE_UNSUPPORTED,"GPU greedy decode candidate is disabled");
#else
    if(s && s->mtp_enabled)
        return fail(e,LIE_UNSUPPORTED,"GPU greedy step is reserved for plain AR sessions");
    if(!next_token || phase!=LIE_GLM53_DECODE)
        return fail(e,LIE_INVALID,"Greedy token output requires decode phase");
    return step_token(s,phase,token,NULL,0,1,next_token,e);
#endif
}
lie_status lie_glm53_session_read_logits(lie_glm53_session *s,float *logits,
    size_t capacity,lie_error *e) {
    if(!s || !logits)return fail(e,LIE_INVALID,"Invalid GLM logits readback");
    if(!pthread_equal(s->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"Wrong GLM session calling thread");
    if(s->failed)return fail(e,LIE_BACKEND_FAILED,"GLM session is poisoned");
    if(!s->last_logits_device_only)
        return fail(e,LIE_INVALID,"No device-only greedy logits are pending");
    const uint32_t vocab=lie_glm53_model_info(s->model)->vocab;
    if(capacity<vocab)return fail(e,LIE_BUFFER_SMALL,"GLM logits buffer is too small");
    lie_status status=lie_gguf_payload_check_identity(s->payload,e);
    if(status==LIE_OK)status=lie_glm53_gpu_read(s->gpu,s->logits,logits,
        (size_t)vocab*sizeof(float),e);
    if(status==LIE_OK)for(uint32_t i=0;i<vocab;++i)if(!isfinite(logits[i])) {
        status=fail(e,LIE_BACKEND_FAILED,"Non-finite GLM logits");break;
    }
    if(status==LIE_OK)status=lie_gguf_payload_check_identity(s->payload,e);
    if(status==LIE_OK)s->last_logits_device_only=0;else s->failed=1;
    return status;
}
lie_status lie_glm53_session_prefill(lie_glm53_session *s,const int32_t *tokens,
    size_t count,float *logits,size_t capacity,lie_error *e) {
    if(!s || !tokens || !count || !logits)return fail(e,LIE_INVALID,"Invalid GLM prefill input or logits output");
    if(!pthread_equal(s->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Wrong GLM session calling thread");
    if(s->failed)return fail(e,LIE_BACKEND_FAILED,"GLM session is poisoned");
#if LIE_GLM53_BATCH_PREFILL
    if(s->mtp_checkpoint_active)return fail(e,LIE_INVALID,"GLM MTP accepted-prefix decision is pending");
#endif
    if(s->mtp_predictor_checkpoint_active)
        return fail(e,LIE_INVALID,"GLM MTP predictor draft transaction is active");
    if(capacity<154880)return fail(e,LIE_BUFFER_SMALL,"GLM logits buffer is too small");
    if(count>s->context-s->position)return fail(e,LIE_RESOURCE_LIMIT,"GLM prefill exceeds context");
    for(size_t i=0;i<count;++i)if(tokens[i]<0 || tokens[i]>=154880)
        return fail(e,LIE_INVALID,"Invalid GLM prefill token");
#if LIE_GLM53_BATCH_PREFILL
    lie_status status=s->mtp_enabled?
        lie_glm53_session_prefill_batch(s,tokens,count,logits,NULL,NULL,NULL,1,e):
        lie_glm53_session_prefill_batch(s,tokens,count,logits,NULL,NULL,NULL,0,e);
    if(status==LIE_OK)s->last_logits_device_only=0;
    return status;
#else
    if(s->mtp_enabled)
        return fail(e,LIE_UNSUPPORTED,"GLM MTP prefill requires batched projection support");
    for(size_t i=0;i<count;++i) {
        int last=i+1==count;
        lie_status status=step_token(s,LIE_GLM53_PREFILL,tokens[i],last?logits:NULL,last?capacity:0,last,NULL,e);
        if(status!=LIE_OK)return status;
    }
    return LIE_OK;
#endif
}
lie_status lie_glm53_session_step(lie_glm53_session *s,int32_t token,
    float *logits,size_t capacity,lie_error *e) {
    return lie_glm53_session_step_phase(s,LIE_GLM53_PREFILL,token,logits,capacity,e);
}
