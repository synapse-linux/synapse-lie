/* SPDX-License-Identifier: MIT */
#define _XOPEN_SOURCE 700
#include "lie/glm53_session.h"
#include "gpu_internal.h"
#include "matrix_plan.h"
#include "session_internal.h"
#include "phase_policy.h"
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifndef LIE_GLM53_QWEN_PROJECTIONS
#define LIE_GLM53_QWEN_PROJECTIONS 0
#endif
#ifndef LIE_GLM53_QWEN_PROJECTIONS_PREFILL
#define LIE_GLM53_QWEN_PROJECTIONS_PREFILL LIE_GLM53_QWEN_PROJECTIONS
#endif
#ifndef LIE_GLM53_QWEN_PROJECTIONS_DECODE
#define LIE_GLM53_QWEN_PROJECTIONS_DECODE LIE_GLM53_QWEN_PROJECTIONS
#endif
#ifndef LIE_GLM53_GPU_SCOPES
#define LIE_GLM53_GPU_SCOPES 0
#endif
#ifndef LIE_GLM53_GPU_SCOPES_PREFILL
#define LIE_GLM53_GPU_SCOPES_PREFILL LIE_GLM53_GPU_SCOPES
#endif
#ifndef LIE_GLM53_GPU_SCOPES_DECODE
#define LIE_GLM53_GPU_SCOPES_DECODE LIE_GLM53_GPU_SCOPES
#endif
#ifndef LIE_GLM53_FUSED_DECODE
#define LIE_GLM53_FUSED_DECODE (LIE_GLM53_QWEN_PROJECTIONS_DECODE && LIE_GLM53_GPU_SCOPES_DECODE)
#endif
#ifndef LIE_GLM53_GREEDY_DECODE
#define LIE_GLM53_GREEDY_DECODE 0
#endif
#ifndef LIE_GLM53_BATCH_PREFILL
#define LIE_GLM53_BATCH_PREFILL 0
#endif
#ifndef LIE_GLM53_MTP_PREDICTOR_HISTORY
#define LIE_GLM53_MTP_PREDICTOR_HISTORY 0
#endif
#ifndef LIE_GLM53_MTP_PRIME_NORMS
#define LIE_GLM53_MTP_PRIME_NORMS 0
#endif
#ifndef LIE_GLM53_PREFILL_CHUNK4096
#define LIE_GLM53_PREFILL_CHUNK4096 0
#endif
#ifndef LIE_GLM53_KYOJIN_KDA
#define LIE_GLM53_KYOJIN_KDA 0
#endif
#ifndef LIE_GLM53_KYOJIN_KDA_DECODE_GROUP
#define LIE_GLM53_KYOJIN_KDA_DECODE_GROUP 0
#endif
#ifndef LIE_GLM53_Q8_RECON_HGEMM
#define LIE_GLM53_Q8_RECON_HGEMM 0
#endif
#ifndef LIE_GLM53_BF16_MATRIX
#define LIE_GLM53_BF16_MATRIX 0
#endif
#ifndef LIE_GLM53_ROUTER_MATRIX
#define LIE_GLM53_ROUTER_MATRIX 0
#endif
#ifndef LIE_GLM53_HC_SPLIT_COLLAPSE_DECODE
#define LIE_GLM53_HC_SPLIT_COLLAPSE_DECODE 0
#endif
#ifndef LIE_GLM53_INDEX_CANDIDATE_DIAG
#define LIE_GLM53_INDEX_CANDIDATE_DIAG 0
#endif
#ifndef LIE_GLM53_DSA_DECODE_SPLIT
#define LIE_GLM53_DSA_DECODE_SPLIT 0
#endif
#if LIE_GLM53_KYOJIN_KDA
#include "kda_chunk_internal.h"
#endif

typedef lie_glm53_gpu_buffer buffer;
struct lie_glm53_session {
    const lie_glm53_model *model;
    lie_glm53_matrix_catalog matrix_catalog;
    lie_glm53_dispatch_observer *dispatch_observer;
#if LIE_GLM53_KYOJIN_KDA_DECODE_GROUP
    bool kda_lowrank_grouped[LIE_GLM53_LAYERS];
#endif
    lie_gguf_payload *payload;
    lie_glm53_gpu *gpu;
    buffer *mapping,*weights[LIE_GLM53_LAYERS][LIE_GLM53_ROLE_COUNT],*global[LIE_GLM53_ROLE_COUNT];
    buffer *conv[LIE_GLM53_TRUNK],*recurrent[LIE_GLM53_TRUNK];
    buffer *latent[LIE_GLM53_TRUNK],*pool[LIE_GLM53_TRUNK],*tail[LIE_GLM53_TRUNK];
    buffer *mtp_latent,*mtp_pool,*mtp_tail,*mtp_predictor_checkpoint_tail,*mtp_carry;
#if LIE_GLM53_MTP_PREDICTOR_HISTORY
    buffer *mtp_predictor_first_tail;
    uint32_t mtp_predictor_history_count;
#endif
    buffer *mtp_pending_hidden;
    buffer *mtp_argmax,*step_argmax;
    buffer *mtp_step_hidden_mapping;
    float *mtp_step_hidden;
    int last_logits_device_only;
    uint32_t mtp_position,mtp_predictor_checkpoint_position;
    int mtp_predictor_checkpoint_active,mtp_predictor_checkpoint_pending_valid;
    int mtp_pending_valid;
    int32_t mtp_predictor_checkpoint_pending_token,mtp_pending_token;
#if LIE_GLM53_BATCH_PREFILL
    buffer *mtp_checkpoint_conv[LIE_GLM53_TRUNK];
    buffer *mtp_checkpoint_recurrent[LIE_GLM53_TRUNK];
    buffer *mtp_checkpoint_tail[LIE_GLM53_TRUNK];
    buffer *mtp_history_conv_store[LIE_GLM53_TRUNK];
    buffer *mtp_history_recurrent_store[LIE_GLM53_TRUNK];
    buffer *mtp_history_tail_store[LIE_GLM53_TRUNK];
    buffer *mtp_history_conv[LIE_GLM53_TRUNK][LIE_GLM53_MTP_MAX_DRAFT];
    buffer *mtp_history_recurrent[LIE_GLM53_TRUNK][LIE_GLM53_MTP_MAX_DRAFT];
    buffer *mtp_history_tail[LIE_GLM53_TRUNK][LIE_GLM53_MTP_MAX_DRAFT];
    int32_t mtp_pending_tokens[LIE_GLM53_MTP_MAX_DRAFT];
    uint32_t mtp_checkpoint_position,mtp_pending_count;
    uint32_t mtp_state_history_count;
    int mtp_checkpoint_active;
#endif
    buffer *hc[3],*flat,*mix,*split,*collapsed,*norm,*attention,*ffn,*zero;
    buffer *q,*k,*v,*gate,*beta,*out_gate,*kda_out,*lowrank,*lowrank_gate;
    buffer *q_rank,*q_rank_norm,*dsa_q,*kv,*kv_norm,*q_low,*attended,*heads;
    buffer *index_raw,*index_gate,*index_q,*index_weights,*scores,*selected;
    buffer *dsa_decode_scratch;
    buffer *ff_gate,*ff_up,*ff_mid,*ff_shared,*ff_expert,*route_logits,*route_ids,*route_weights,*logits;
    buffer *qwen_scratch;
#if LIE_GLM53_BATCH_PREFILL
    buffer *batch[GB_BUFFERS];
    buffer *mtp_logits,*mtp_hidden;
    buffer *mtp_logits_rows[LIE_GLM53_MTP_MAX_DRAFT];
    buffer *mtp_hidden_rows[LIE_GLM53_MTP_MAX_DRAFT];
    lie_glm53_batch_plan batch_plan;
    float *pending_logits;
    float *pending_mtp_logits,*pending_mtp_hidden;
#endif
    uint32_t context,position;
    lie_glm53_phase phase;
    int mtp_enabled;
    pthread_t owner;
    atomic_bool cancelled;
    int failed;
};
static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static lie_status allocate(lie_glm53_session *s,buffer **out,size_t bytes,lie_error *e) {
    return lie_glm53_gpu_alloc(s->gpu,bytes,out,e);
}
static uint64_t phase_clock_ns(void) {
    struct timespec t;
    if(clock_gettime(CLOCK_MONOTONIC,&t) || t.tv_sec<0 || t.tv_nsec<0 ||
       t.tv_nsec>=1000000000 || (uint64_t)t.tv_sec>(UINT64_MAX-(uint64_t)t.tv_nsec)/1000000000)
        return 0;
    return (uint64_t)t.tv_sec*1000000000+(uint64_t)t.tv_nsec;
}
static uint64_t phase_elapsed_ns(uint64_t start,uint64_t end) {
    return start && end>=start ? end-start : 0;
}
static lie_status bind_matrix_plans(lie_glm53_session *s,
    const lie_glm53_matrix_catalog *resolved,lie_error *e) {
    const lie_glm53_matrix_profile profile={
        LIE_GLM53_QWEN_PROJECTIONS_PREFILL,
        LIE_GLM53_QWEN_PROJECTIONS_DECODE,
        LIE_GLM53_BATCH_PREFILL,
        LIE_GLM53_KDA_QKV_DECODE_GROUP};
    lie_status status=LIE_OK;
    if(resolved)s->matrix_catalog=*resolved;
    else status=lie_glm53_matrix_catalog_from_model(s->model,&profile,
        &s->matrix_catalog,e);
#if LIE_GLM53_KYOJIN_KDA_DECODE_GROUP
    for(unsigned layer=0;status==LIE_OK && layer<LIE_GLM53_LAYERS;++layer)
        status=lie_glm53_kda_lowrank_group_plan_make(
            lie_glm53_weight(s->model,layer,LIE_GLM53_KDA_F_A),
            lie_glm53_weight(s->model,layer,LIE_GLM53_KDA_BETA),
            lie_glm53_weight(s->model,layer,LIE_GLM53_KDA_G_A),
            true,true,&s->kda_lowrank_grouped[layer],e);
#endif
    return status;
}
lie_status lie_glm53_session_close(lie_glm53_session **ptr,lie_error *e) {
    if(!ptr || !*ptr)return LIE_OK;
    lie_glm53_session *s=*ptr;
    if(!pthread_equal(s->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Wrong GLM session calling thread");
    lie_status status=lie_glm53_gpu_close(&s->gpu,e);
    lie_gguf_payload_close(&s->payload);
    free(s->mtp_step_hidden);
#if LIE_GLM53_BATCH_PREFILL
    free(s->pending_logits);
    free(s->pending_mtp_logits);
    free(s->pending_mtp_hidden);
#endif
    free(s);*ptr=NULL;return status;
}
static lie_status session_open_mode(const lie_glm53_model *model,uint32_t context,
    uint32_t prefill_chunk,int mtp,const lie_glm53_matrix_catalog *resolved,
    lie_glm53_dispatch_observer *observer,
    lie_glm53_session **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing GLM session output");
    *out=NULL;
    if(!context || !prefill_chunk || prefill_chunk>context ||
       prefill_chunk>(LIE_GLM53_PREFILL_CHUNK4096?4096u:2048u))
        return fail(e,LIE_INVALID,"Invalid GLM session prefill chunk capacity");
    lie_glm53_state_capacity plan;
    const char *trace_env=getenv("LIE_GLM53_PHASE_TRACE");
    const int trace=trace_env && trace_env[0]=='1' && trace_env[1]=='\0';
    const uint64_t trace_start=trace?phase_clock_ns():0;
    lie_status status=lie_glm53_state_plan(model,context,&plan,e);if(status!=LIE_OK)return status;
    const uint64_t plan_end=trace?phase_clock_ns():0;
    lie_glm53_session *s=calloc(1,sizeof(*s));
    if(!s)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate GLM session");
    s->owner=pthread_self();s->model=model;s->context=context;
    s->dispatch_observer=observer;
    s->mtp_enabled=mtp;
    atomic_init(&s->cancelled,0);
    status=lie_gguf_payload_open(lie_glm53_model_catalog(model),&s->payload,e);
    if(status==LIE_OK)status=bind_matrix_plans(s,resolved,e);
    const uint64_t payload_end=trace?phase_clock_ns():0;
    if(status==LIE_OK)status=lie_glm53_gpu_open(&s->gpu,e);
    const uint64_t gpu_open_end=trace?phase_clock_ns():0;
    size_t map_bytes=0;const void *map=lie_gguf_payload_data(s->payload,&map_bytes);
    if(status==LIE_OK)status=lie_glm53_gpu_register(s->gpu,map,map_bytes,&s->mapping,e);
    const uint64_t register_end=trace?phase_clock_ns():0;
    /* The model catalog has 46 indexed blocks: trunk 0..44 and the embedded
     * MTP predictor at 45. Bind every block to its own view. Global tensors
     * occupy a separate sentinel slot and must not alias block 45. All views
     * share the registered read-only GGUF mapping; this adds no weight copy. */
    for(uint32_t layer=0;status==LIE_OK && layer<LIE_GLM53_LAYERS;++layer) {
        for(unsigned role=0;status==LIE_OK && role<LIE_GLM53_ROLE_COUNT;++role) {
            const lie_gguf_tensor *t=lie_glm53_weight(model,layer,(lie_glm53_role)role);
            if(!t)continue;
            const void *data=NULL;size_t bytes=0;
            status=lie_gguf_payload_tensor(s->payload,t->name,&data,&bytes,e);
            if(status==LIE_OK)status=lie_glm53_gpu_view(s->gpu,s->mapping,
                (size_t)((const unsigned char *)data-(const unsigned char *)map),
                bytes,&s->weights[layer][role],e);
        }
    }
    for(unsigned role=0;status==LIE_OK && role<LIE_GLM53_ROLE_COUNT;++role) {
        const lie_gguf_tensor *t=lie_glm53_weight(model,LIE_GLM53_GLOBAL_LAYER,
            (lie_glm53_role)role);
        if(!t)continue;
        const void *data=NULL;size_t bytes=0;
        status=lie_gguf_payload_tensor(s->payload,t->name,&data,&bytes,e);
        if(status==LIE_OK)status=lie_glm53_gpu_view(s->gpu,s->mapping,
            (size_t)((const unsigned char *)data-(const unsigned char *)map),
            bytes,&s->global[role],e);
    }
    const uint64_t views_end=trace?phase_clock_ns():0;
#define ALLOC(field,bytes) do { if(status==LIE_OK)status=allocate(s,&s->field,(size_t)(bytes),e); } while(0)
    for(unsigned layer=0;layer<LIE_GLM53_TRUNK;++layer) {
        if(layer%4!=3) {ALLOC(conv[layer],9*8192*4);ALLOC(recurrent[layer],64*128*128*4);}
        else {ALLOC(latent[layer],(uint64_t)context*512*2);ALLOC(pool[layer],(uint64_t)(context/4?context/4:1)*128*2);ALLOC(tail[layer],2*4*128*4);}
    }
    const uint64_t state_alloc_end=trace?phase_clock_ns():0;
    if(mtp) {
        /* Layer 45 is an independent DSA predictor. Keep its rolling state
         * separate from trunk layer 43; allocate it only for MTP admission. */
        ALLOC(mtp_latent,(uint64_t)context*512*2);
        ALLOC(mtp_pool,(uint64_t)(context/4?context/4:1)*128*2);
        ALLOC(mtp_tail,2*4*128*4);
        ALLOC(mtp_predictor_checkpoint_tail,2*4*128*4);
#if LIE_GLM53_MTP_PREDICTOR_HISTORY
        ALLOC(mtp_predictor_first_tail,2*4*128*4);
#endif
        ALLOC(mtp_carry,4096*4);
        ALLOC(mtp_pending_hidden,4096*4);
        ALLOC(mtp_argmax,LIE_GLM53_MTP_MAX_DRAFT*2*4);
        if(status==LIE_OK) {
            s->mtp_step_hidden=malloc(4096*sizeof(float));
            if(!s->mtp_step_hidden)
                status=fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate GLM MTP step staging");
            else status=lie_glm53_gpu_register(s->gpu,s->mtp_step_hidden,
                4096*sizeof(float),&s->mtp_step_hidden_mapping,e);
        }
    }
    const uint64_t mtp_alloc_end=trace?phase_clock_ns():0;
    for(unsigned i=0;i<3;++i)ALLOC(hc[i],4*4096*4);
    ALLOC(flat,4*4096*4);ALLOC(mix,24*4);ALLOC(split,24*4);ALLOC(collapsed,4096*4);ALLOC(norm,4096*4);
    ALLOC(attention,4096*4);ALLOC(ffn,4096*4);ALLOC(zero,4096*4);
    ALLOC(q,8192*4);ALLOC(k,8192*4);ALLOC(v,8192*4);ALLOC(gate,8192*4);ALLOC(beta,64*4);ALLOC(out_gate,8192*4);ALLOC(kda_out,8192*4);ALLOC(lowrank,128*4);
#if LIE_GLM53_KYOJIN_KDA_DECODE_GROUP
    ALLOC(lowrank_gate,128*4);
#endif
    ALLOC(q_rank,1536*4);ALLOC(q_rank_norm,1536*4);ALLOC(dsa_q,64*256*4);ALLOC(kv,512*4);ALLOC(kv_norm,512*4);
    ALLOC(q_low,64*512*4);ALLOC(attended,64*512*4);ALLOC(heads,64*256*4);
    ALLOC(index_raw,128*4);ALLOC(index_gate,128*4);ALLOC(index_q,32*128*4);ALLOC(index_weights,32*4);
    ALLOC(scores,(uint64_t)(context/4?context/4:1)*4);ALLOC(selected,2051*4);
#if LIE_GLM53_GREEDY_DECODE
    ALLOC(step_argmax,2*sizeof(int32_t));
#endif
#if LIE_GLM53_DSA_DECODE_SPLIT
    ALLOC(dsa_decode_scratch,LIE_GLM53_DSA_DECODE_SCRATCH_BYTES);
#endif
    ALLOC(ff_gate,12288*4);ALLOC(ff_up,12288*4);ALLOC(ff_mid,12288*4);ALLOC(ff_shared,4096*4);ALLOC(ff_expert,4096*4);
    ALLOC(route_logits,288*4);ALLOC(route_ids,8*4);ALLOC(route_weights,8*4);ALLOC(logits,154880*4);
    if(LIE_GLM53_QWEN_PROJECTIONS_PREFILL || LIE_GLM53_QWEN_PROJECTIONS_DECODE)
        ALLOC(qwen_scratch,16384/32*36+4);
    const uint64_t operator_alloc_end=trace?phase_clock_ns():0;
#if LIE_GLM53_BATCH_PREFILL
    if(status==LIE_OK)status=lie_glm53_batch_plan_make_for_prefill(context,
        prefill_chunk,&s->batch_plan,e);
    for(unsigned i=0;status==LIE_OK && i<GB_BUFFERS;++i) {
        if(lie_glm53_batch_stage_backing(i,context)!=(int)i)continue;
#if LIE_GLM53_BATCH_FLAT_HC2_ALIAS
        if(i==GB_FLAT) {
            if(s->batch_plan.bytes[GB_HC2]<s->batch_plan.bytes[GB_FLAT])
                status=fail(e,LIE_RESOURCE_LIMIT,"HC2 backing is too small for aliased flat prefill workspace");
            else s->batch[i]=s->batch[GB_HC2];
            continue;
        }
#endif
        status=allocate(s,&s->batch[i],s->batch_plan.bytes[i],e);
    }
    if(status==LIE_OK)lie_glm53_batch_bind_stage_reuse((void **)s->batch,context);
    if(status==LIE_OK) {
        s->pending_logits=malloc(154880*sizeof(float));
        if(!s->pending_logits)status=fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate completed GLM logits staging");
    }
    if(status==LIE_OK && mtp) {
        const size_t rows=LIE_GLM53_MTP_MAX_DRAFT;
        for(unsigned layer=0;status==LIE_OK && layer<LIE_GLM53_TRUNK;++layer) {
            if(layer%4!=3) {
                const size_t conv_bytes=9u*8192u*4u;
                const size_t recurrent_bytes=64u*128u*128u*4u;
                status=allocate(s,&s->mtp_checkpoint_conv[layer],9*8192*4,e);
                if(status==LIE_OK)status=allocate(s,&s->mtp_checkpoint_recurrent[layer],64*128*128*4,e);
                if(status==LIE_OK)status=allocate(s,&s->mtp_history_conv_store[layer],
                    LIE_GLM53_MTP_MAX_DRAFT*conv_bytes,e);
                if(status==LIE_OK)status=allocate(s,&s->mtp_history_recurrent_store[layer],
                    LIE_GLM53_MTP_MAX_DRAFT*recurrent_bytes,e);
                for(unsigned slot=0;status==LIE_OK && slot<LIE_GLM53_MTP_MAX_DRAFT;++slot) {
                    status=lie_glm53_gpu_view(s->gpu,s->mtp_history_conv_store[layer],
                        slot*conv_bytes,conv_bytes,&s->mtp_history_conv[layer][slot],e);
                    if(status==LIE_OK)status=lie_glm53_gpu_view(s->gpu,
                        s->mtp_history_recurrent_store[layer],slot*recurrent_bytes,
                        recurrent_bytes,&s->mtp_history_recurrent[layer][slot],e);
                }
            } else {
                const size_t tail_bytes=2u*4u*128u*4u;
                status=allocate(s,&s->mtp_checkpoint_tail[layer],2*4*128*4,e);
                if(status==LIE_OK)status=allocate(s,&s->mtp_history_tail_store[layer],
                    LIE_GLM53_MTP_MAX_DRAFT*tail_bytes,e);
                for(unsigned slot=0;status==LIE_OK && slot<LIE_GLM53_MTP_MAX_DRAFT;++slot)
                    status=lie_glm53_gpu_view(s->gpu,s->mtp_history_tail_store[layer],
                        slot*tail_bytes,tail_bytes,&s->mtp_history_tail[layer][slot],e);
            }
        }
        if(status==LIE_OK)status=allocate(s,&s->mtp_logits,rows*154880*sizeof(float),e);
        if(status==LIE_OK)status=allocate(s,&s->mtp_hidden,rows*4096*sizeof(float),e);
        if(status==LIE_OK) {
            s->pending_mtp_logits=malloc(rows*154880*sizeof(float));
            s->pending_mtp_hidden=malloc(rows*4096*sizeof(float));
            if(!s->pending_mtp_logits || !s->pending_mtp_hidden)
                status=fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate GLM MTP verification staging");
        }
        for(size_t i=0;status==LIE_OK && i<rows;++i) {
            status=lie_glm53_gpu_view(s->gpu,s->mtp_logits,
                i*154880*sizeof(float),154880*sizeof(float),&s->mtp_logits_rows[i],e);
            if(status==LIE_OK)status=lie_glm53_gpu_view(s->gpu,s->mtp_hidden,
                i*4096*sizeof(float),4096*sizeof(float),&s->mtp_hidden_rows[i],e);
        }
    }
    const uint64_t batch_alloc_end=trace?phase_clock_ns():0;
#endif
#undef ALLOC
    if(status==LIE_OK)status=lie_gguf_payload_check_identity(s->payload,e);
    const uint64_t identity_end=trace?phase_clock_ns():0;
    if(trace) {
        fprintf(stderr,
            "{\"event\":\"glm53_session_open_timing\",\"context\":%u,\"chunk\":%u,\"mtp\":%s,\"status\":%d,\"plan_ns\":%llu,\"payload_open_ns\":%llu,\"gpu_open_ns\":%llu,\"weight_register_ns\":%llu,\"weight_views_ns\":%llu,\"state_alloc_ns\":%llu,\"mtp_alloc_ns\":%llu,\"operator_alloc_ns\":%llu,\"batch_alloc_ns\":%llu,\"identity_check_ns\":%llu,\"total_ns\":%llu}\n",
            context,prefill_chunk,mtp?"true":"false",(int)status,
            (unsigned long long)phase_elapsed_ns(trace_start,plan_end),
            (unsigned long long)phase_elapsed_ns(plan_end,payload_end),
            (unsigned long long)phase_elapsed_ns(payload_end,gpu_open_end),
            (unsigned long long)phase_elapsed_ns(gpu_open_end,register_end),
            (unsigned long long)phase_elapsed_ns(register_end,views_end),
            (unsigned long long)phase_elapsed_ns(views_end,state_alloc_end),
            (unsigned long long)phase_elapsed_ns(state_alloc_end,mtp_alloc_end),
            (unsigned long long)phase_elapsed_ns(mtp_alloc_end,operator_alloc_end),
#if LIE_GLM53_BATCH_PREFILL
            (unsigned long long)phase_elapsed_ns(operator_alloc_end,batch_alloc_end),
#else
            (unsigned long long)0,
#endif
            (unsigned long long)phase_elapsed_ns(
#if LIE_GLM53_BATCH_PREFILL
                batch_alloc_end,
#else
                operator_alloc_end,
#endif
                identity_end),
            (unsigned long long)phase_elapsed_ns(trace_start,identity_end));
        fflush(stderr);
    }
    if(status!=LIE_OK) {lie_glm53_session_close(&s,NULL);return status;}
    *out=s;return LIE_OK;
}
lie_status lie_glm53_session_open(const lie_glm53_model *model,uint32_t context,
    lie_glm53_session **out,lie_error *e) {
    const uint32_t chunk=LIE_GLM53_PREFILL_CHUNK4096?4096u:2048u;
    return session_open_mode(model,context,context<chunk?context:chunk,0,NULL,NULL,out,e);
}
lie_status lie_glm53_session_open_with_prefill_chunk(
    const lie_glm53_model *model,uint32_t context,uint32_t prefill_chunk,
    lie_glm53_session **out,lie_error *e) {
    return session_open_mode(model,context,prefill_chunk,0,NULL,NULL,out,e);
}
lie_status lie_glm53_session_open_mtp(const lie_glm53_model *model,uint32_t context,
    lie_glm53_session **out,lie_error *e) {
    const uint32_t chunk=LIE_GLM53_PREFILL_CHUNK4096?4096u:2048u;
    return session_open_mode(model,context,context<chunk?context:chunk,1,NULL,NULL,out,e);
}
lie_status lie_glm53_session_open_mtp_with_prefill_chunk(
    const lie_glm53_model *model,uint32_t context,uint32_t prefill_chunk,
    lie_glm53_session **out,lie_error *e) {
    return session_open_mode(model,context,prefill_chunk,1,NULL,NULL,out,e);
}
lie_status lie_glm53_session_open_resolved(const lie_glm53_model *model,
    const lie_glm53_matrix_catalog *catalog,lie_glm53_dispatch_observer *observer,
    uint32_t context,
    uint32_t prefill_chunk,bool mtp,lie_glm53_session **out,lie_error *e) {
    if(!catalog)return fail(e,LIE_INVALID,"Missing admitted GLM matrix catalog");
    return session_open_mode(model,context,prefill_chunk,mtp,catalog,observer,out,e);
}
#if LIE_GLM53_BATCH_PREFILL
static lie_status mtp_checkpoint_copy(lie_glm53_session *s,int restore,lie_error *e) {
    lie_status status=lie_glm53_gpu_scope_begin(s->gpu,e);
    int scope=status==LIE_OK;
    for(unsigned layer=0;status==LIE_OK && layer<LIE_GLM53_TRUNK;++layer) {
        if(layer%4!=3) {
            buffer *conv_out=restore?s->conv[layer]:s->mtp_checkpoint_conv[layer];
            buffer *conv_in=restore?s->mtp_checkpoint_conv[layer]:s->conv[layer];
            buffer *rec_out=restore?s->recurrent[layer]:s->mtp_checkpoint_recurrent[layer];
            buffer *rec_in=restore?s->mtp_checkpoint_recurrent[layer]:s->recurrent[layer];
            status=lie_glm53_gpu_copy(s->gpu,conv_out,conv_in,9*8192*4,e);
            if(status==LIE_OK)status=lie_glm53_gpu_copy(s->gpu,rec_out,rec_in,
                64*128*128*4,e);
        } else {
            buffer *tail_out=restore?s->tail[layer]:s->mtp_checkpoint_tail[layer];
            buffer *tail_in=restore?s->mtp_checkpoint_tail[layer]:s->tail[layer];
            status=lie_glm53_gpu_copy(s->gpu,tail_out,tail_in,2*4*128*4,e);
        }
    }
    if(scope) {
        lie_status drained=lie_glm53_gpu_scope_end(s->gpu,status==LIE_OK?e:NULL);
        if(status==LIE_OK)status=drained;
    }
    return status;
}
static lie_status mtp_checkpoint_save(lie_glm53_session *s,lie_error *e) {
    if(!s->mtp_enabled || !s->position || s->mtp_checkpoint_active)
        return fail(e,LIE_INVALID,"GLM MTP checkpoint requires an idle nonempty frontier");
    s->mtp_checkpoint_position=s->position;
    lie_status status=mtp_checkpoint_copy(s,0,e);
    if(status!=LIE_OK)s->failed=1;
    return status;
}
static lie_status mtp_checkpoint_restore(lie_glm53_session *s,lie_error *e) {
    lie_status status=mtp_checkpoint_copy(s,1,e);
    if(status!=LIE_OK) {s->failed=1;return status;}
    s->position=s->mtp_checkpoint_position;
    return LIE_OK;
}
static lie_status mtp_checkpoint_restore_history(lie_glm53_session *s,
    uint32_t accepted,lie_error *e) {
    if(!accepted)return mtp_checkpoint_restore(s,e);
    if(accepted>s->mtp_state_history_count ||
       accepted>LIE_GLM53_MTP_MAX_DRAFT)
        return fail(e,LIE_INVALID,"GLM MTP accepted state snapshot is unavailable");
    const unsigned slot=accepted-1u;
    lie_status status=lie_glm53_gpu_scope_begin(s->gpu,e);
    int scope=status==LIE_OK;
    for(unsigned layer=0;status==LIE_OK && layer<LIE_GLM53_TRUNK;++layer) {
        if(layer%4!=3) {
            status=lie_glm53_gpu_copy(s->gpu,s->conv[layer],
                s->mtp_history_conv[layer][slot],9u*8192u*4u,e);
            if(status==LIE_OK)status=lie_glm53_gpu_copy(s->gpu,s->recurrent[layer],
                s->mtp_history_recurrent[layer][slot],64u*128u*128u*4u,e);
        } else {
            status=lie_glm53_gpu_copy(s->gpu,s->tail[layer],
                s->mtp_history_tail[layer][slot],2u*4u*128u*4u,e);
        }
    }
    if(scope) {
        lie_status drained=lie_glm53_gpu_scope_end(s->gpu,status==LIE_OK?e:NULL);
        if(status==LIE_OK)status=drained;
    }
    if(status!=LIE_OK) {s->failed=1;return status;}
    s->position=s->mtp_checkpoint_position+accepted;
    return LIE_OK;
}
#endif
static lie_status mtp_predictor_checkpoint_copy(lie_glm53_session *s,
    int restore,lie_error *e) {
    lie_status status=lie_glm53_gpu_scope_begin(s->gpu,e);
    int scope=status==LIE_OK;
    if(status==LIE_OK)status=lie_glm53_gpu_copy(s->gpu,
        restore?s->mtp_tail:s->mtp_predictor_checkpoint_tail,
        restore?s->mtp_predictor_checkpoint_tail:s->mtp_tail,2*4*128*4,e);
    if(scope) {
        lie_status drained=lie_glm53_gpu_scope_end(s->gpu,status==LIE_OK?e:NULL);
        if(status==LIE_OK)status=drained;
    }
    return status;
}
static lie_status mtp_predictor_checkpoint_save(lie_glm53_session *s,
    lie_error *e) {
    if(!s->mtp_enabled || s->mtp_predictor_checkpoint_active)
        return fail(e,LIE_INVALID,"GLM MTP predictor already has a pending burst");
    lie_status status=mtp_predictor_checkpoint_copy(s,0,e);
    if(status!=LIE_OK) {s->failed=1;return status;}
    s->mtp_predictor_checkpoint_position=s->mtp_position;
    s->mtp_predictor_checkpoint_pending_valid=s->mtp_pending_valid;
    s->mtp_predictor_checkpoint_pending_token=s->mtp_pending_token;
    s->mtp_predictor_checkpoint_active=1;
    return LIE_OK;
}
static lie_status mtp_predictor_checkpoint_restore(lie_glm53_session *s,
    lie_error *e) {
    lie_status status=mtp_predictor_checkpoint_copy(s,1,e);
    if(status!=LIE_OK) {s->failed=1;return status;}
    s->mtp_position=s->mtp_predictor_checkpoint_position;
    s->mtp_pending_valid=s->mtp_predictor_checkpoint_pending_valid;
    s->mtp_pending_token=s->mtp_predictor_checkpoint_pending_token;
    return LIE_OK;
}
static inline lie_status observed_matrix(lie_glm53_session *s,
    lie_glm53_role role,unsigned route,lie_status status) {
    if(status==LIE_OK)
        lie_glm53_dispatch_observe(s->dispatch_observer,
            s->phase==LIE_GLM53_DECODE,role,route);
    return status;
}
static lie_status matrix(lie_glm53_session *s,unsigned layer,lie_glm53_role role,buffer *out,const buffer *x,unsigned bank,lie_error *e) {
    const lie_gguf_tensor *t=lie_glm53_weight(s->model,layer,role);
    if(!t || t->rank<2 || t->rank>3)return fail(e,LIE_BACKEND_FAILED,"Missing GLM matrix binding");
    const buffer *w=layer==LIE_GLM53_GLOBAL_LAYER?s->global[role]:s->weights[layer][role];
    if(!s->matrix_catalog.valid[role])
        return fail(e,LIE_BACKEND_FAILED,"Missing GLM matrix selection plan");
    lie_glm53_matrix_plan plan=s->matrix_catalog.plans[s->phase==LIE_GLM53_DECODE][role];
    plan.bank=bank;
#if LIE_GLM53_BATCH_PREFILL
    if(plan.variant==GLM53_MATRIX_HC_DECODE) {
        if(bank)
            return fail(e,LIE_BACKEND_FAILED,"Unexpected Flash decode mHC binding");
        return observed_matrix(s,role,GLM53_MATRIX_HC_DECODE,
            lie_glm53_gpu_hc_decode(s->gpu,out,w,x,e));
    }
#if LIE_GLM53_QWEN_PROJECTIONS_DECODE
    if(plan.variant==GLM53_MATRIX_LOWRANK_DECODE) {
        if(bank)
            return fail(e,LIE_BACKEND_FAILED,"Unexpected Flash decode low-rank binding");
        return observed_matrix(s,role,GLM53_MATRIX_LOWRANK_DECODE,
            lie_glm53_gpu_qwen_matvec(s->gpu,out,s->qwen_scratch,w,
                plan.gguf_type,plan.k,plan.m,plan.experts,bank,x,1,e));
    }
#endif
#endif
#if LIE_GLM53_QWEN_PROJECTIONS_PREFILL || LIE_GLM53_QWEN_PROJECTIONS_DECODE
    if(plan.variant==GLM53_MATRIX_QWEN_DECODE_BATCH1) {
        const lie_glm53_qwen_projection p={out,w,plan.gguf_type,plan.m,
            plan.experts,plan.bank,1};
        return observed_matrix(s,role,GLM53_MATRIX_QWEN_DECODE_BATCH1,
            lie_glm53_gpu_qwen_matvecs_decode(s->gpu,s->qwen_scratch,x,
                plan.k,&p,1,e));
    }
    if(plan.variant==GLM53_MATRIX_QWEN_SINGLE)
        return observed_matrix(s,role,GLM53_MATRIX_QWEN_SINGLE,
            lie_glm53_gpu_qwen_matvec(s->gpu,out,s->qwen_scratch,w,
                plan.gguf_type,plan.k,plan.m,plan.experts,plan.bank,x,
                plan.decode_split,e));
#endif
    return observed_matrix(s,role,GLM53_MATRIX_GENERIC,
        lie_glm53_gpu_matvec(s->gpu,out,w,plan.gguf_type,plan.k,plan.m,
            plan.experts,plan.bank,x,0,e));
}
static lie_status matrix_pair(lie_glm53_session *s,unsigned layer,
    lie_glm53_role a,lie_glm53_role b,buffer *out_a,buffer *out_b,
    const buffer *x,unsigned bank,lie_error *e) {
#if LIE_GLM53_QWEN_PROJECTIONS_PREFILL || LIE_GLM53_QWEN_PROJECTIONS_DECODE
    const lie_gguf_tensor *ta=lie_glm53_weight(s->model,layer,a);
    const lie_gguf_tensor *tb=lie_glm53_weight(s->model,layer,b);
    if(!ta || !tb || !s->matrix_catalog.valid[a] || !s->matrix_catalog.valid[b])
        return fail(e,LIE_BACKEND_FAILED,"Missing GLM paired matrix binding");
    lie_glm53_matrix_plan first=s->matrix_catalog.plans[s->phase==LIE_GLM53_DECODE][a];
    lie_glm53_matrix_plan second=s->matrix_catalog.plans[s->phase==LIE_GLM53_DECODE][b];
    first.bank=bank;second.bank=bank;
    lie_glm53_matrix_pair_plan plan;
    lie_status planned_status=lie_glm53_matrix_pair_plan_from_resolved(
        &first,&second,s->phase==LIE_GLM53_DECODE,&plan,e);
    if(planned_status!=LIE_OK)return planned_status;
    if(plan.variant==GLM53_MATRIX_QWEN_PAIR_DECODE ||
       plan.variant==GLM53_MATRIX_QWEN_PAIR_PREFILL) {
        const lie_glm53_qwen_projection p[2]={
            {out_a,s->weights[layer][a],plan.first.gguf_type,plan.first.m,
                plan.first.experts,bank,1},
            {out_b,s->weights[layer][b],plan.second.gguf_type,plan.second.m,
                plan.second.experts,bank,1}};
        lie_status status=plan.variant==GLM53_MATRIX_QWEN_PAIR_DECODE?
            lie_glm53_gpu_qwen_matvecs_decode(s->gpu,s->qwen_scratch,x,plan.first.k,p,2,e):
            lie_glm53_gpu_qwen_matvecs(s->gpu,s->qwen_scratch,x,plan.first.k,p,2,e);
        if(status==LIE_OK) {
            observed_matrix(s,a,plan.variant,status);
            observed_matrix(s,b,plan.variant,status);
        }
        return status;
    }
#endif
    lie_status status=matrix(s,layer,a,out_a,x,bank,e);
    return status==LIE_OK?matrix(s,layer,b,out_b,x,bank,e):status;
}
#define DO(call) do {lie_status result=(call);if(result!=LIE_OK)return result;} while(0)
#if LIE_GLM53_BATCH_PREFILL
#include "decode.inc"
#endif
static lie_status hc_pre(lie_glm53_session *s,unsigned layer,buffer *residual,int ffn,lie_error *e) {
#if LIE_GLM53_HC_FUSED_DECODE
    if(s->phase==LIE_GLM53_DECODE) {
        const lie_glm53_role fn_role=ffn?LIE_GLM53_HC_FFN_FN:LIE_GLM53_HC_ATTN_FN;
        if(!s->matrix_catalog.valid[fn_role] ||
           s->matrix_catalog.plans[1][fn_role].variant!=GLM53_MATRIX_HC_DECODE)
            return fail(e,LIE_BACKEND_FAILED,"Unexpected Flash fused mHC decode binding");
        lie_status launched=lie_glm53_gpu_hc_fused_decode(s->gpu,s->collapsed,s->split,
            s->qwen_scratch,residual,
            s->weights[layer][fn_role],
            s->weights[layer][ffn?LIE_GLM53_HC_FFN_SCALE:LIE_GLM53_HC_ATTN_SCALE],
            s->weights[layer][ffn?LIE_GLM53_HC_FFN_BASE:LIE_GLM53_HC_ATTN_BASE],e);
        DO(observed_matrix(s,fn_role,GLM53_MATRIX_HC_DECODE,launched));
        return lie_glm53_gpu_rms(s->gpu,s->norm,s->collapsed,
            s->weights[layer][ffn?LIE_GLM53_FFN_NORM:LIE_GLM53_ATTN_NORM],4096,1e-5f,e);
    }
#endif
    DO(lie_glm53_gpu_rms(s->gpu,s->flat,residual,NULL,16384,1e-5f,e));
    DO(matrix(s,layer,ffn?LIE_GLM53_HC_FFN_FN:LIE_GLM53_HC_ATTN_FN,s->mix,s->flat,0,e));
#if LIE_GLM53_HC_SPLIT_COLLAPSE_DECODE
    if(s->phase==LIE_GLM53_DECODE) {
        DO(lie_glm53_gpu_hc_split_collapse_decode(s->gpu,s->collapsed,s->split,
            residual,s->mix,s->weights[layer][ffn?LIE_GLM53_HC_FFN_SCALE:LIE_GLM53_HC_ATTN_SCALE],
            s->weights[layer][ffn?LIE_GLM53_HC_FFN_BASE:LIE_GLM53_HC_ATTN_BASE],e));
        return lie_glm53_gpu_rms(s->gpu,s->norm,s->collapsed,
            s->weights[layer][ffn?LIE_GLM53_FFN_NORM:LIE_GLM53_ATTN_NORM],4096,1e-5f,e);
    }
#endif
    DO(lie_glm53_gpu_hc_split(s->gpu,s->split,s->mix,s->weights[layer][ffn?LIE_GLM53_HC_FFN_SCALE:LIE_GLM53_HC_ATTN_SCALE],s->weights[layer][ffn?LIE_GLM53_HC_FFN_BASE:LIE_GLM53_HC_ATTN_BASE],e));
    DO(lie_glm53_gpu_hc_collapse(s->gpu,s->collapsed,residual,s->split,4096,0,e));
    return lie_glm53_gpu_rms(s->gpu,s->norm,s->collapsed,s->weights[layer][ffn?LIE_GLM53_FFN_NORM:LIE_GLM53_ATTN_NORM],4096,1e-5f,e);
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
        DO(matrix_pair(s,layer,LIE_GLM53_KDA_Q,LIE_GLM53_KDA_K,s->q,s->k,s->norm,0,e));
        DO(matrix(s,layer,LIE_GLM53_KDA_V,s->v,s->norm,0,e));
    }
#else
    DO(matrix_pair(s,layer,LIE_GLM53_KDA_Q,LIE_GLM53_KDA_K,s->q,s->k,s->norm,0,e));
    DO(matrix(s,layer,LIE_GLM53_KDA_V,s->v,s->norm,0,e));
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
        DO(matrix(s,layer,LIE_GLM53_KDA_F_B,s->gate,s->lowrank,0,e));
        DO(matrix(s,layer,LIE_GLM53_KDA_G_B,s->out_gate,s->lowrank_gate,0,e));
    } else {
        DO(matrix(s,layer,LIE_GLM53_KDA_F_A,s->lowrank,s->norm,0,e));
        DO(matrix(s,layer,LIE_GLM53_KDA_F_B,s->gate,s->lowrank,0,e));
        DO(matrix(s,layer,LIE_GLM53_KDA_BETA,s->beta,s->norm,0,e));
        DO(matrix(s,layer,LIE_GLM53_KDA_G_A,s->lowrank,s->norm,0,e));
        DO(matrix(s,layer,LIE_GLM53_KDA_G_B,s->out_gate,s->lowrank,0,e));
    }
#else
    DO(matrix(s,layer,LIE_GLM53_KDA_F_A,s->lowrank,s->norm,0,e));DO(matrix(s,layer,LIE_GLM53_KDA_F_B,s->gate,s->lowrank,0,e));
    DO(matrix(s,layer,LIE_GLM53_KDA_BETA,s->beta,s->norm,0,e));
    DO(matrix(s,layer,LIE_GLM53_KDA_G_A,s->lowrank,s->norm,0,e));DO(matrix(s,layer,LIE_GLM53_KDA_G_B,s->out_gate,s->lowrank,0,e));
#endif
    buffer *inputs[GLM_KDA_BUFFERS]={s->kda_out,s->conv[layer],s->recurrent[layer],s->q,s->k,s->v,s->gate,s->beta,s->out_gate,
        s->weights[layer][LIE_GLM53_KDA_Q_CONV],s->weights[layer][LIE_GLM53_KDA_K_CONV],s->weights[layer][LIE_GLM53_KDA_V_CONV],s->weights[layer][LIE_GLM53_KDA_A_LOG],s->weights[layer][LIE_GLM53_KDA_DT_BIAS],s->weights[layer][LIE_GLM53_KDA_O_NORM]};
    DO(lie_glm53_gpu_kda(s->gpu,inputs,64,e));
    return matrix(s,layer,LIE_GLM53_KDA_OUTPUT,s->attention,s->kda_out,0,e);
}
static lie_status dsa_state(lie_glm53_session *s,unsigned layer,
    buffer *latent,buffer *pool,buffer *tail,uint32_t position,lie_error *e) {
    DO(matrix(s,layer,LIE_GLM53_ATTN_Q_A,s->q_rank,s->norm,0,e));
    DO(lie_glm53_gpu_rms(s->gpu,s->q_rank_norm,s->q_rank,s->weights[layer][LIE_GLM53_ATTN_Q_A_NORM],1536,1e-5f,e));
    DO(matrix(s,layer,LIE_GLM53_ATTN_Q_B,s->dsa_q,s->q_rank_norm,0,e));
    DO(matrix(s,layer,LIE_GLM53_ATTN_KV_A_MQA,s->kv,s->norm,0,e));
    DO(lie_glm53_gpu_rms(s->gpu,s->kv_norm,s->kv,s->weights[layer][LIE_GLM53_ATTN_KV_A_NORM],512,1e-5f,e));
    DO(lie_glm53_gpu_store_latent(s->gpu,latent,s->kv_norm,position,s->context,e));
    DO(matrix(s,layer,LIE_GLM53_INDEXER_ATTN_K,s->index_raw,s->norm,0,e));DO(matrix(s,layer,LIE_GLM53_INDEXER_POOL_GATE,s->index_gate,s->norm,0,e));
    DO(lie_glm53_gpu_pool(s->gpu,pool,tail,s->index_raw,s->index_gate,s->weights[layer][LIE_GLM53_INDEXER_K_NORM],s->weights[layer][LIE_GLM53_INDEXER_K_NORM_BIAS],s->weights[layer][LIE_GLM53_INDEXER_POOL_APE],position,s->context,e));
    if(position+1>2048) {DO(matrix(s,layer,LIE_GLM53_INDEXER_ATTN_Q_B,s->index_q,s->q_rank_norm,0,e));DO(matrix(s,layer,LIE_GLM53_INDEXER_PROJ,s->index_weights,s->norm,0,e));}
#if LIE_GLM53_BATCH_PREFILL
    if(s->phase==LIE_GLM53_DECODE)
        DO(lie_glm53_gpu_index_decode(s->gpu,s->selected,s->scores,pool,s->index_q,s->index_weights,position+1,s->context,e));
    else
#endif
    DO(lie_glm53_gpu_index(s->gpu,s->selected,s->scores,pool,s->index_q,s->index_weights,position+1,s->context,e));
#if LIE_GLM53_BATCH_PREFILL
    if(s->phase==LIE_GLM53_DECODE)DO(decode_heads(s,layer,LIE_GLM53_ATTN_K_B,s->q_low,s->dsa_q,e));
    else
#endif
    DO(lie_glm53_gpu_project_heads(s->gpu,s->q_low,s->weights[layer][LIE_GLM53_ATTN_K_B],8,256,512,64,s->dsa_q,e));
    if(s->phase==LIE_GLM53_DECODE) {
#if LIE_GLM53_DSA_DECODE_SPLIT
        DO(lie_glm53_gpu_latent_attention_split(s->gpu,s->attended,s->q_low,
            latent,s->selected,s->dsa_decode_scratch,position+1,
            s->context,e));
#else
        DO(lie_glm53_gpu_latent_attention(s->gpu,s->attended,s->q_low,
            latent,s->selected,position+1,s->context,e));
#endif
    } else DO(lie_glm53_gpu_latent_attention(s->gpu,s->attended,s->q_low,
        latent,s->selected,position+1,s->context,e));
#if LIE_GLM53_BATCH_PREFILL
    if(s->phase==LIE_GLM53_DECODE)DO(decode_heads(s,layer,LIE_GLM53_ATTN_V_B,s->heads,s->attended,e));
    else
#endif
    DO(lie_glm53_gpu_project_heads(s->gpu,s->heads,s->weights[layer][LIE_GLM53_ATTN_V_B],8,512,256,64,s->attended,e));
    return matrix(s,layer,LIE_GLM53_ATTN_OUTPUT,s->attention,s->heads,0,e);
}
static lie_status dsa(lie_glm53_session *s,unsigned layer,lie_error *e) {
    return dsa_state(s,layer,s->latent[layer],s->pool[layer],s->tail[layer],
        s->position,e);
}
static lie_status feed_forward(lie_glm53_session *s,unsigned layer,lie_error *e) {
    if(layer<3) {
        DO(matrix_pair(s,layer,LIE_GLM53_FFN_GATE,LIE_GLM53_FFN_UP,s->ff_gate,s->ff_up,s->norm,0,e));
        DO(lie_glm53_gpu_swiglu(s->gpu,s->ff_mid,s->ff_gate,s->ff_up,12288,10,e));
        return matrix(s,layer,LIE_GLM53_FFN_DOWN,s->ffn,s->ff_mid,0,e);
    }
    DO(matrix_pair(s,layer,LIE_GLM53_FFN_GATE_SHEXP,LIE_GLM53_FFN_UP_SHEXP,s->ff_gate,s->ff_up,s->norm,0,e));
    DO(lie_glm53_gpu_swiglu(s->gpu,s->ff_mid,s->ff_gate,s->ff_up,2048,10,e));DO(matrix(s,layer,LIE_GLM53_FFN_DOWN_SHEXP,s->ff_shared,s->ff_mid,0,e));
    DO(matrix(s,layer,LIE_GLM53_FFN_GATE_INP,s->route_logits,s->norm,0,e));
    DO(lie_glm53_gpu_route(s->gpu,s->route_ids,s->route_weights,s->route_logits,s->weights[layer][LIE_GLM53_EXP_PROBS_B_BIAS],e));
#if LIE_GLM53_BATCH_PREFILL
#if LIE_GLM53_FUSED_DECODE && LIE_GLM53_QWEN_PROJECTIONS_DECODE && LIE_GLM53_GPU_SCOPES_DECODE
    if(s->phase==LIE_GLM53_DECODE)return decode_experts(s,layer,e);
#endif
#endif
    int32_t ids[8];float weights[8];
    DO(lie_glm53_gpu_read(s->gpu,s->route_ids,ids,sizeof(ids),e));DO(lie_glm53_gpu_read(s->gpu,s->route_weights,weights,sizeof(weights),e));
    for(unsigned slot=0;slot<8;++slot) {
        if(ids[slot]<0 || ids[slot]>=288 || !isfinite(weights[slot]))return fail(e,LIE_BACKEND_FAILED,"Invalid GLM expert selection");
        DO(matrix_pair(s,layer,LIE_GLM53_FFN_GATE_EXPS,LIE_GLM53_FFN_UP_EXPS,s->ff_gate,s->ff_up,s->norm,(unsigned)ids[slot],e));
        DO(lie_glm53_gpu_swiglu(s->gpu,s->ff_mid,s->ff_gate,s->ff_up,2048,10,e));DO(matrix(s,layer,LIE_GLM53_FFN_DOWN_EXPS,s->ff_expert,s->ff_mid,(unsigned)ids[slot],e));
        DO(lie_glm53_gpu_add(s->gpu,s->ffn,slot?s->ffn:s->zero,s->ff_expert,4096,weights[slot],e));
    }
    return lie_glm53_gpu_add(s->gpu,s->ffn,s->ffn,s->ff_shared,4096,1,e);
}
#undef DO
lie_status lie_glm53_session_mtp_step(lie_glm53_session *s,int32_t token,
    const float *input_hidden,size_t input_hidden_count,int32_t *next_token,
    float *output_hidden,size_t output_hidden_count,lie_error *e) {
    if(!s || token<0 || token>=154880 || !next_token || !output_hidden)
        return fail(e,LIE_INVALID,"Invalid GLM MTP step input");
    if(!pthread_equal(s->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"Wrong GLM session calling thread");
    if(s->failed)return fail(e,LIE_BACKEND_FAILED,"GLM session is poisoned");
    if(!s->mtp_enabled)return fail(e,LIE_UNSUPPORTED,"GLM session was not admitted for MTP");
    if(!s->mtp_predictor_checkpoint_active)
        return fail(e,LIE_INVALID,"GLM MTP predictor draft transaction is not active");
    if((input_hidden && input_hidden_count<4096) ||
       (!input_hidden && (!s->mtp_pending_valid || input_hidden_count)) ||
       output_hidden_count<4096)
        return fail(e,LIE_BUFFER_SMALL,"GLM MTP step buffers are too small");
    if(s->mtp_pending_valid && token!=s->mtp_pending_token)
        return fail(e,LIE_INVALID,"GLM MTP step token does not match the pending prompt row");
    if(s->mtp_position>=s->context)
        return fail(e,LIE_RESOURCE_LIMIT,"GLM MTP predictor context is full");
#if LIE_GLM53_MTP_PREDICTOR_HISTORY
    if(s->mtp_position<s->mtp_predictor_checkpoint_position ||
       s->mtp_position-s->mtp_predictor_checkpoint_position>=LIE_GLM53_MTP_MAX_DRAFT)
        return fail(e,LIE_RESOURCE_LIMIT,"GLM MTP predictor history is full");
    const unsigned history_slot=s->mtp_position-s->mtp_predictor_checkpoint_position;
#endif
#if LIE_GLM53_BATCH_PREFILL
    if(s->mtp_checkpoint_active)
        return fail(e,LIE_INVALID,"GLM MTP accepted-prefix decision is pending");
#endif
    const size_t hidden_bytes=4096*sizeof(float);
    uintptr_t token_begin=(uintptr_t)next_token,hidden_begin=(uintptr_t)output_hidden;
    if(token_begin>UINTPTR_MAX-sizeof(*next_token) || hidden_begin>UINTPTR_MAX-hidden_bytes ||
       (token_begin<hidden_begin+hidden_bytes && hidden_begin<token_begin+sizeof(*next_token)))
        return fail(e,LIE_INVALID,"GLM MTP step outputs overlap");
    for(size_t i=0;input_hidden && i<4096;++i)if(!isfinite(input_hidden[i]))
        return fail(e,LIE_INVALID,"GLM MTP input hidden state is non-finite");
    if(atomic_load_explicit(&s->cancelled,memory_order_acquire))
        return fail(e,LIE_CANCELLED,"GLM session cancelled");

    const lie_glm53_phase previous_phase=s->phase;
    s->phase=LIE_GLM53_DECODE;
    int32_t greedy[2]={-1,1};
#if LIE_GLM53_BATCH_PREFILL
    uint32_t fault=0;
#endif
    lie_status status=LIE_GLM53_GPU_SCOPES_DECODE?lie_glm53_gpu_scope_begin(s->gpu,e):LIE_OK;
    const int submitted_scope=LIE_GLM53_GPU_SCOPES_DECODE && status==LIE_OK;
    if(status==LIE_OK)status=lie_gguf_payload_check_identity(s->payload,e);
#if LIE_GLM53_BATCH_PREFILL
    if(status==LIE_OK)status=lie_glm53_gpu_copy(s->gpu,s->batch[GB_FAULT],s->zero,4,e);
#endif
    if(status==LIE_OK)status=lie_glm53_gpu_embedding(s->gpu,s->collapsed,
        s->global[LIE_GLM53_TOKEN_EMBD],8,4096,154880,(uint32_t)token,e);
    if(status==LIE_OK)status=lie_glm53_gpu_rms(s->gpu,s->hc[0],s->collapsed,
        s->weights[45][LIE_GLM53_NEXTN_ENORM],4096,1e-5f,e);
    if(status==LIE_OK && input_hidden)
        status=lie_glm53_gpu_write(s->gpu,s->hc[1],input_hidden,hidden_bytes,e);
    else if(status==LIE_OK)
        status=lie_glm53_gpu_copy(s->gpu,s->hc[1],s->mtp_pending_hidden,hidden_bytes,e);
    if(status==LIE_OK)status=lie_glm53_gpu_rms(s->gpu,s->hc[1],s->hc[1],
        s->weights[45][LIE_GLM53_NEXTN_HNORM],4096,1e-5f,e);
    if(status==LIE_OK)status=lie_glm53_gpu_concat(s->gpu,s->flat,s->hc[0],
        s->hc[1],4096,e);
    if(status==LIE_OK)status=matrix(s,45,LIE_GLM53_NEXTN_EH_PROJ,
        s->collapsed,s->flat,0,e);
    if(status==LIE_OK)status=lie_glm53_gpu_copy(s->gpu,s->hc[0],s->collapsed,
        hidden_bytes,e);
    if(status==LIE_OK)status=lie_glm53_gpu_rms(s->gpu,s->norm,s->hc[0],
        s->weights[45][LIE_GLM53_ATTN_NORM],4096,1e-5f,e);
    if(status==LIE_OK)status=dsa_state(s,45,s->mtp_latent,s->mtp_pool,
        s->mtp_tail,s->mtp_position,e);
#if LIE_GLM53_MTP_PREDICTOR_HISTORY
    /* Only the first draft consumes the pending target hidden state. Later
     * drafts consume predictor hidden states, while accepted-prefix replay
     * consumes verified target hidden states; their tails are not equivalent. */
    if(status==LIE_OK && history_slot==0u)
        status=lie_glm53_gpu_copy(s->gpu,s->mtp_predictor_first_tail,
            s->mtp_tail,2u*4u*128u*4u,e);
#endif
    if(status==LIE_OK)status=lie_glm53_gpu_add(s->gpu,s->hc[1],s->hc[0],
        s->attention,4096,1,e);
    if(status==LIE_OK)status=lie_glm53_gpu_rms(s->gpu,s->norm,s->hc[1],
        s->weights[45][LIE_GLM53_FFN_NORM],4096,1e-5f,e);
    if(status==LIE_OK)status=feed_forward(s,45,e);
    if(status==LIE_OK)status=lie_glm53_gpu_add(s->gpu,s->hc[2],s->hc[1],
        s->ffn,4096,1,e);
    if(status==LIE_OK)status=lie_glm53_gpu_rms(s->gpu,s->norm,s->hc[2],
        s->weights[45][LIE_GLM53_NEXTN_SHARED_HEAD_NORM],4096,1e-5f,e);
    if(status==LIE_OK)status=lie_glm53_gpu_round_half(s->gpu,s->norm,4096,e);
    if(status==LIE_OK)status=matrix(s,LIE_GLM53_GLOBAL_LAYER,LIE_GLM53_OUTPUT,
        s->logits,s->norm,0,e);
    if(status==LIE_OK)status=lie_glm53_gpu_argmax(s->gpu,s->mtp_argmax,
        s->logits,154880,1,e);
#if LIE_GLM53_BATCH_PREFILL
    if(status==LIE_OK && submitted_scope)
        status=lie_glm53_gpu_read_deferred(s->gpu,s->batch[GB_FAULT],
            &fault,sizeof(fault),e);
#endif
    if(status==LIE_OK && submitted_scope)
        status=lie_glm53_gpu_read_deferred(s->gpu,s->mtp_argmax,greedy,
            sizeof(greedy),e);
    if(status==LIE_OK && submitted_scope)
        status=lie_glm53_gpu_read_deferred(s->gpu,s->norm,s->mtp_step_hidden,
            hidden_bytes,e);
    if(submitted_scope) {
        lie_status drained=lie_glm53_gpu_scope_end(s->gpu,status==LIE_OK?e:NULL);
        if(status==LIE_OK)status=drained;
    }
#if LIE_GLM53_BATCH_PREFILL
    if(status==LIE_OK && !submitted_scope) {
        status=lie_glm53_gpu_read(s->gpu,s->batch[GB_FAULT],&fault,sizeof(fault),e);
    }
    if(status==LIE_OK && fault)status=fail(e,LIE_BACKEND_FAILED,
        "Invalid GLM MTP expert selection");
#endif
    if(status==LIE_OK)status=lie_gguf_payload_check_identity(s->payload,e);
    if(status==LIE_OK && atomic_load_explicit(&s->cancelled,memory_order_acquire))
        status=fail(e,LIE_CANCELLED,"GLM session cancelled before MTP publication");
    if(status==LIE_OK && !submitted_scope)status=lie_glm53_gpu_read(s->gpu,
        s->mtp_argmax,greedy,sizeof(greedy),e);
    if(status==LIE_OK && !submitted_scope)status=lie_glm53_gpu_read(s->gpu,
        s->norm,s->mtp_step_hidden,hidden_bytes,e);
    if(status==LIE_OK && (greedy[1] || greedy[0]<0 || greedy[0]>=154880))
        status=fail(e,LIE_BACKEND_FAILED,"Invalid or non-finite GLM MTP logits");
    if(status==LIE_OK)for(size_t i=0;i<4096;++i)
        if(!isfinite(s->mtp_step_hidden[i])) {
            status=fail(e,LIE_BACKEND_FAILED,"Non-finite GLM MTP hidden state");break;
        }
    if(status==LIE_OK)status=lie_gguf_payload_check_identity(s->payload,e);
    if(status==LIE_OK && atomic_load_explicit(&s->cancelled,memory_order_acquire))
        status=fail(e,LIE_CANCELLED,"GLM session cancelled before MTP publication");
    s->phase=previous_phase;
    if(status!=LIE_OK) {s->failed=1;return status;}
    *next_token=greedy[0];
    memcpy(output_hidden,s->mtp_step_hidden,hidden_bytes);
    s->mtp_pending_valid=0;
    ++s->mtp_position;
#if LIE_GLM53_MTP_PREDICTOR_HISTORY
    if(history_slot==0u)s->mtp_predictor_history_count=1u;
#endif
    return LIE_OK;
}
#if LIE_GLM53_BATCH_PREFILL
static lie_status mtp_prime_batch(lie_glm53_session *,uint32_t,uint32_t,lie_error *);
#endif
lie_status lie_glm53_session_mtp_prime(lie_glm53_session *s,
    const int32_t *tokens,size_t count,const float *input_hidden,
    size_t hidden_count,lie_error *e) {
    if(!s || !tokens || !count || !input_hidden)
        return fail(e,LIE_INVALID,"Invalid GLM MTP prime input");
    if(!pthread_equal(s->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"Wrong GLM session calling thread");
    if(s->failed)return fail(e,LIE_BACKEND_FAILED,"GLM session is poisoned");
    if(!s->mtp_enabled)return fail(e,LIE_UNSUPPORTED,"GLM session was not admitted for MTP");
    if(count>SIZE_MAX/4096 || hidden_count<count*4096)
        return fail(e,LIE_BUFFER_SMALL,"GLM MTP prime hidden rows are too small");
    if(s->mtp_predictor_checkpoint_active)
        return fail(e,LIE_INVALID,"GLM MTP predictor draft transaction is active");
    if(s->mtp_pending_valid)
        return fail(e,LIE_INVALID,"GLM MTP prompt row must be consumed before cache priming");
    if(count>s->context-s->mtp_position)
        return fail(e,LIE_RESOURCE_LIMIT,"GLM MTP prime exceeds predictor context");
#if !LIE_GLM53_BATCH_PREFILL
    return fail(e,LIE_UNSUPPORTED,"GLM MTP prompt priming requires batched projection support");
#else
    if(count>s->batch_plan.tokens)
        return fail(e,LIE_RESOURCE_LIMIT,"GLM MTP prime exceeds one configured prefill chunk");
    if(s->mtp_checkpoint_active)
        return fail(e,LIE_INVALID,"GLM MTP accepted-prefix decision is pending");
    for(size_t i=0;i<count;++i)if(tokens[i]<0 || tokens[i]>=154880)
        return fail(e,LIE_INVALID,"Invalid GLM MTP prime token");
    const size_t hidden_elements=count*4096;
    for(size_t i=0;i<hidden_elements;++i)if(!isfinite(input_hidden[i]))
        return fail(e,LIE_INVALID,"GLM MTP prime hidden state is non-finite");
    if(atomic_load_explicit(&s->cancelled,memory_order_acquire))
        return fail(e,LIE_CANCELLED,"GLM session cancelled");
    lie_status status=lie_gguf_payload_check_identity(s->payload,e);
    if(status==LIE_OK)status=lie_glm53_gpu_write(s->gpu,s->batch[GB_TOKENS],
        tokens,count*sizeof(*tokens),e);
    if(status==LIE_OK)status=lie_glm53_gpu_write(s->gpu,s->batch[GB_HC1],
        input_hidden,hidden_elements*sizeof(float),e);
    if(status==LIE_OK && LIE_GLM53_GPU_SCOPES_PREFILL)
        status=lie_glm53_gpu_scope_begin(s->gpu,e);
    const int submitted_scope=LIE_GLM53_GPU_SCOPES_PREFILL && status==LIE_OK;
    if(status==LIE_OK)status=mtp_prime_batch(s,s->mtp_position,(uint32_t)count,e);
    if(submitted_scope) {
        lie_status drained=lie_glm53_gpu_scope_end(s->gpu,status==LIE_OK?e:NULL);
        if(status==LIE_OK)status=drained;
    }
    if(status==LIE_OK)status=lie_gguf_payload_check_identity(s->payload,e);
    if(status==LIE_OK && atomic_load_explicit(&s->cancelled,memory_order_acquire))
        status=fail(e,LIE_CANCELLED,"GLM session cancelled before MTP prime publication");
    if(status!=LIE_OK) {s->failed=1;return status;}
    s->mtp_position+=(uint32_t)count;
    return LIE_OK;
#endif
}
lie_status lie_glm53_session_mtp_draft_begin(lie_glm53_session *s,
    lie_error *e) {
    if(!s)return fail(e,LIE_INVALID,"Missing GLM MTP session");
    if(!pthread_equal(s->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"Wrong GLM session calling thread");
    if(s->failed)return fail(e,LIE_BACKEND_FAILED,"GLM session is poisoned");
    if(!s->mtp_enabled)return fail(e,LIE_UNSUPPORTED,"GLM session was not admitted for MTP");
#if LIE_GLM53_BATCH_PREFILL
    if(s->mtp_checkpoint_active)
        return fail(e,LIE_INVALID,"GLM MTP target-verification decision is pending");
#endif
    if(atomic_load_explicit(&s->cancelled,memory_order_acquire))
        return fail(e,LIE_CANCELLED,"GLM session cancelled");
    lie_status status=lie_gguf_payload_check_identity(s->payload,e);
    if(status==LIE_OK)status=mtp_predictor_checkpoint_save(s,e);
    if(status==LIE_OK)status=lie_gguf_payload_check_identity(s->payload,e);
#if LIE_GLM53_MTP_PREDICTOR_HISTORY
    if(status==LIE_OK)s->mtp_predictor_history_count=0;
#endif
    if(status!=LIE_OK && s->mtp_predictor_checkpoint_active)s->failed=1;
    return status;
}
lie_status lie_glm53_session_mtp_abort_draft(lie_glm53_session *s,
    lie_error *e) {
    if(!s)return fail(e,LIE_INVALID,"Missing GLM MTP session");
    if(!pthread_equal(s->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"Wrong GLM session calling thread");
    if(s->failed)return fail(e,LIE_BACKEND_FAILED,"GLM session is poisoned");
    if(!s->mtp_enabled || !s->mtp_predictor_checkpoint_active)
        return fail(e,LIE_INVALID,"GLM MTP predictor has no pending draft");
    lie_status status=lie_gguf_payload_check_identity(s->payload,e);
    if(status==LIE_OK)status=mtp_predictor_checkpoint_restore(s,e);
    if(status==LIE_OK)status=lie_gguf_payload_check_identity(s->payload,e);
    if(status!=LIE_OK) {s->failed=1;return status;}
    s->mtp_predictor_checkpoint_active=0;
#if LIE_GLM53_MTP_PREDICTOR_HISTORY
    s->mtp_predictor_history_count=0;
#endif
    return LIE_OK;
}
lie_status lie_glm53_session_mtp_commit_input_prefix(lie_glm53_session *s,
    const int32_t *tokens,size_t count,const float *input_hidden,
    size_t hidden_count,lie_error *e) {
    if(!s)return fail(e,LIE_INVALID,"Missing GLM MTP session");
    if(!pthread_equal(s->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"Wrong GLM session calling thread");
    if(s->failed)return fail(e,LIE_BACKEND_FAILED,"GLM session is poisoned");
    if(!s->mtp_enabled || !s->mtp_predictor_checkpoint_active)
        return fail(e,LIE_INVALID,"GLM MTP predictor has no pending draft");
#if LIE_GLM53_BATCH_PREFILL
    if(s->mtp_checkpoint_active)
        return fail(e,LIE_INVALID,"GLM MTP target-verification decision is pending");
#endif
    if(count && (!tokens || !input_hidden))
        return fail(e,LIE_INVALID,"Missing GLM MTP accepted input rows");
    if(count>SIZE_MAX/4096 || hidden_count<count*4096)
        return fail(e,LIE_BUFFER_SMALL,"GLM MTP accepted hidden rows are too small");
    if(count>s->context-s->mtp_predictor_checkpoint_position)
        return fail(e,LIE_RESOURCE_LIMIT,"GLM MTP accepted prefix exceeds predictor context");
#if LIE_GLM53_BATCH_PREFILL
    if(count>s->batch_plan.tokens)
        return fail(e,LIE_RESOURCE_LIMIT,"GLM MTP accepted prefix exceeds one prefill chunk");
#else
    if(count)return fail(e,LIE_UNSUPPORTED,"GLM MTP accepted-prefix rebuild requires batched projection support");
#endif
    for(size_t i=0;i<count;++i)if(tokens[i]<0 || tokens[i]>=154880)
        return fail(e,LIE_INVALID,"Invalid GLM MTP accepted token");
    const size_t elements=count*4096;
    for(size_t i=0;i<elements;++i)if(!isfinite(input_hidden[i]))
        return fail(e,LIE_INVALID,"GLM MTP accepted hidden state is non-finite");
    lie_status status=lie_gguf_payload_check_identity(s->payload,e);
    if(status==LIE_OK)status=mtp_predictor_checkpoint_restore(s,e);
    if(status!=LIE_OK) {s->failed=1;return status;}
    s->mtp_predictor_checkpoint_active=0;
#if LIE_GLM53_MTP_PREDICTOR_HISTORY
    s->mtp_predictor_history_count=0;
#endif
    if(atomic_load_explicit(&s->cancelled,memory_order_acquire))
        return fail(e,LIE_CANCELLED,"GLM MTP burst cancelled before accepted-prefix publication");
    if(count) {
        s->mtp_pending_valid=0;
        status=lie_glm53_session_mtp_prime(s,tokens,count,input_hidden,
            hidden_count,e);
    }
    if(status!=LIE_OK && status!=LIE_CANCELLED)s->failed=1;
    return status;
}
lie_status lie_glm53_session_mtp_reconcile_verified(lie_glm53_session *s,
    const int32_t *tokens,size_t count,const float *target_hidden_after,
    size_t hidden_count,lie_error *e) {
    if(!s)return fail(e,LIE_INVALID,"Missing GLM MTP session");
    if(!pthread_equal(s->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"Wrong GLM session calling thread");
    if(s->failed)return fail(e,LIE_BACKEND_FAILED,"GLM session is poisoned");
    if(!s->mtp_enabled || !s->mtp_predictor_checkpoint_active)
        return fail(e,LIE_INVALID,"GLM MTP predictor has no pending draft");
#if LIE_GLM53_BATCH_PREFILL
    if(s->mtp_checkpoint_active)
        return fail(e,LIE_INVALID,"GLM MTP target-verification decision is pending");
#endif
    if(count>LIE_GLM53_MTP_MAX_DRAFT+1u || (count && (!tokens || !target_hidden_after)))
        return fail(e,LIE_INVALID,"Invalid GLM MTP verified output rows");
    if(count>SIZE_MAX/4096 || hidden_count<count*4096)
        return fail(e,LIE_BUFFER_SMALL,"GLM MTP verified hidden rows are too small");
    if(!s->mtp_predictor_checkpoint_pending_valid ||
       s->mtp_predictor_checkpoint_position>=s->context ||
       s->mtp_predictor_checkpoint_position+1u+count!=s->position)
        return fail(e,LIE_INVALID,"GLM MTP target and predictor frontiers do not reconcile");
    if(count>s->context-s->mtp_predictor_checkpoint_position)
        return fail(e,LIE_RESOURCE_LIMIT,"GLM MTP verified output exceeds predictor context");
    for(size_t i=0;i<count;++i) {
        if(tokens[i]<0 || tokens[i]>=154880)
            return fail(e,LIE_INVALID,"Invalid GLM MTP verified token");
    }
    for(size_t i=0;i<count*4096;++i)if(!isfinite(target_hidden_after[i]))
        return fail(e,LIE_INVALID,"GLM MTP verified hidden state is non-finite");
    if(atomic_load_explicit(&s->cancelled,memory_order_acquire)) {
        lie_status cancelled=lie_gguf_payload_check_identity(s->payload,e);
        if(cancelled==LIE_OK)cancelled=mtp_predictor_checkpoint_restore(s,e);
        if(cancelled==LIE_OK)cancelled=lie_gguf_payload_check_identity(s->payload,e);
        if(cancelled!=LIE_OK) {s->failed=1;return cancelled;}
        s->mtp_predictor_checkpoint_active=0;
#if LIE_GLM53_MTP_PREDICTOR_HISTORY
        s->mtp_predictor_history_count=0;
#endif
        return fail(e,LIE_CANCELLED,"GLM MTP burst cancelled before reconciliation");
    }
#if !LIE_GLM53_BATCH_PREFILL
    (void)tokens;(void)target_hidden_after;(void)hidden_count;
    return fail(e,LIE_UNSUPPORTED,"GLM MTP reconciliation requires batched projection support");
#else
    if(!count) {
        lie_status status=lie_gguf_payload_check_identity(s->payload,e);
        if(status==LIE_OK)status=mtp_predictor_checkpoint_restore(s,e);
        if(status==LIE_OK)status=lie_gguf_payload_check_identity(s->payload,e);
        if(status!=LIE_OK) {s->failed=1;return status;}
        s->mtp_predictor_checkpoint_active=0;
#if LIE_GLM53_MTP_PREDICTOR_HISTORY
        s->mtp_predictor_history_count=0;
#endif
        if(atomic_load_explicit(&s->cancelled,memory_order_acquire))
            return fail(e,LIE_CANCELLED,"GLM MTP burst cancelled before reconciliation");
        return LIE_OK;
    }
#if LIE_GLM53_MTP_PREDICTOR_HISTORY
    if(count==1u && s->mtp_predictor_history_count) {
        /* The first draft consumed the exact pending target input. For later
         * drafts, predictor hidden inputs diverge from verified target hidden
         * inputs, so a longer accepted prefix needs the replay fallback. */
        lie_status status=lie_gguf_payload_check_identity(s->payload,e);
        if(status==LIE_OK)status=lie_glm53_gpu_scope_begin(s->gpu,e);
        const int scope=status==LIE_OK;
        if(status==LIE_OK)status=lie_glm53_gpu_copy(s->gpu,s->mtp_tail,
            s->mtp_predictor_first_tail,2u*4u*128u*4u,e);
        const size_t bytes=4096u*sizeof(float);
        if(status==LIE_OK && count==1u)
            status=lie_glm53_gpu_copy(s->gpu,s->mtp_pending_hidden,
                s->mtp_carry,bytes,e);
        else if(status==LIE_OK)
            status=lie_glm53_gpu_write(s->gpu,s->mtp_pending_hidden,
                target_hidden_after+(count-2u)*4096u,bytes,e);
        if(status==LIE_OK)status=lie_glm53_gpu_write(s->gpu,s->mtp_carry,
            target_hidden_after+(count-1u)*4096u,bytes,e);
        if(scope) {
            lie_status drained=lie_glm53_gpu_scope_end(s->gpu,status==LIE_OK?e:NULL);
            if(status==LIE_OK)status=drained;
        }
        if(status==LIE_OK)status=lie_gguf_payload_check_identity(s->payload,e);
        if(status==LIE_OK && atomic_load_explicit(&s->cancelled,memory_order_acquire))
            status=fail(e,LIE_CANCELLED,"GLM MTP burst cancelled before reconciliation publication");
        if(status!=LIE_OK) {s->failed=1;return status;}
        s->mtp_position=s->mtp_predictor_checkpoint_position+(uint32_t)count;
        s->mtp_predictor_checkpoint_active=0;
        s->mtp_predictor_history_count=0;
        s->mtp_pending_token=tokens[count-1u];
        s->mtp_pending_valid=1;
        return LIE_OK;
    }
#endif
    const size_t bytes=4096*sizeof(float);
    float *rows=malloc((count+1)*4096*sizeof(*rows));
    if(!rows)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate GLM MTP reconciliation rows");
    lie_status status=lie_gguf_payload_check_identity(s->payload,e);
    if(status==LIE_OK)status=lie_glm53_gpu_read(s->gpu,s->mtp_pending_hidden,rows,bytes,e);
    if(status==LIE_OK)
        status=lie_glm53_gpu_read(s->gpu,s->mtp_carry,rows+4096,bytes,e);
    for(size_t i=2;status==LIE_OK && i<count;++i)
        memcpy(rows+i*4096,target_hidden_after+(i-2)*4096,bytes);
    if(status!=LIE_OK) {free(rows);s->failed=1;return status;}

    status=mtp_predictor_checkpoint_restore(s,e);
    if(status!=LIE_OK) {free(rows);s->failed=1;return status;}
    s->mtp_predictor_checkpoint_active=0;
#if LIE_GLM53_MTP_PREDICTOR_HISTORY
    s->mtp_predictor_history_count=0;
#endif
    if(count) {
        int32_t replay[LIE_GLM53_MTP_MAX_DRAFT+1u];
        replay[0]=s->mtp_pending_token;
        if(count>1)memcpy(replay+1,tokens,(count-1)*sizeof(*tokens));
        s->mtp_pending_valid=0;
        size_t done=0;
        while(status==LIE_OK && done<count) {
            size_t chunk=count-done;
            if(chunk>s->batch_plan.tokens)chunk=s->batch_plan.tokens;
            status=lie_glm53_session_mtp_prime(s,replay+done,chunk,
                rows+done*4096,chunk*4096,e);
            if(status==LIE_OK)done+=chunk;
        }
        if(status==LIE_OK) {
            const float *pending_hidden=count==1?rows+4096:target_hidden_after+(count-2)*4096;
            status=lie_gguf_payload_check_identity(s->payload,e);
            if(status==LIE_OK)status=lie_glm53_gpu_write(s->gpu,s->mtp_pending_hidden,
                pending_hidden,bytes,e);
            if(status==LIE_OK)status=lie_glm53_gpu_write(s->gpu,s->mtp_carry,
                target_hidden_after+(count-1)*4096,bytes,e);
            if(status==LIE_OK)status=lie_gguf_payload_check_identity(s->payload,e);
            if(status==LIE_OK && atomic_load_explicit(&s->cancelled,memory_order_acquire))
                status=fail(e,LIE_CANCELLED,"GLM MTP burst cancelled before reconciliation publication");
            if(status==LIE_OK) {
                s->mtp_pending_token=tokens[count-1];
                s->mtp_pending_valid=1;
            }
        }
    }
    free(rows);
    if(status!=LIE_OK)s->failed=1;
    return status;
#endif
}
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
        if(status==LIE_OK)status=feed_forward(s,layer,e);
        if(status==LIE_OK)status=lie_glm53_gpu_hc_expand(s->gpu,s->hc[2],s->ffn,s->hc[1],s->split,4096,e);
        if(status==LIE_OK) {buffer *temporary=s->hc[0];s->hc[0]=s->hc[2];s->hc[2]=temporary;}
        if(status!=LIE_OK && e) {
            char detail[sizeof(e->message)];memcpy(detail,e->message,sizeof(detail));detail[sizeof(detail)-1]=0;
            snprintf(e->message,sizeof(e->message),"GLM layer %u: %.220s",layer,detail);
        }
    }
    if(status==LIE_OK && need_logits)status=lie_glm53_gpu_hc_collapse(s->gpu,s->collapsed,s->hc[0],NULL,4096,1,e);
    if(status==LIE_OK && need_logits)status=lie_glm53_gpu_rms(s->gpu,s->norm,s->collapsed,s->global[LIE_GLM53_OUTPUT_NORM],4096,1e-5f,e);
    if(status==LIE_OK && need_logits)status=matrix(s,LIE_GLM53_GLOBAL_LAYER,LIE_GLM53_OUTPUT,s->logits,s->norm,0,e);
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
#if LIE_GLM53_BATCH_PREFILL
#include "prefill.inc"
#endif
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
        prefill_batch(s,tokens,count,logits,NULL,NULL,NULL,1,e):
        prefill_batch(s,tokens,count,logits,NULL,NULL,NULL,0,e);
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
lie_status lie_glm53_session_prefill_mtp_capture(lie_glm53_session *s,
    const int32_t *tokens,size_t count,float *position_logits,
    size_t logits_capacity,float *target_hidden,size_t hidden_capacity,
    lie_error *e) {
    if(!s || !tokens || !count || !position_logits || !target_hidden)
        return fail(e,LIE_INVALID,"Invalid GLM MTP capture input");
    if(!pthread_equal(s->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"Wrong GLM session calling thread");
    if(s->failed)return fail(e,LIE_BACKEND_FAILED,"GLM session is poisoned");
    if(!s->mtp_enabled)return fail(e,LIE_UNSUPPORTED,"GLM session was not admitted for MTP");
    if(count>LIE_GLM53_MTP_MAX_DRAFT)
        return fail(e,LIE_UNSUPPORTED,"GLM MTP target capture is limited to three proposals");
    if(logits_capacity<count*154880 || hidden_capacity<count*4096)
        return fail(e,LIE_BUFFER_SMALL,"GLM MTP capture output is too small");
    const size_t logits_bytes=count*154880*sizeof(float),hidden_bytes=count*4096*sizeof(float);
    uintptr_t logits_begin=(uintptr_t)position_logits,hidden_begin=(uintptr_t)target_hidden;
    if(logits_begin>UINTPTR_MAX-logits_bytes || hidden_begin>UINTPTR_MAX-hidden_bytes ||
       (logits_begin<hidden_begin+hidden_bytes && hidden_begin<logits_begin+logits_bytes))
        return fail(e,LIE_INVALID,"GLM MTP capture outputs overlap");
    if(count>s->context-s->position)return fail(e,LIE_RESOURCE_LIMIT,"GLM MTP capture exceeds context");
    for(size_t i=0;i<count;++i)if(tokens[i]<0 || tokens[i]>=154880)
        return fail(e,LIE_INVALID,"Invalid GLM MTP target token");
#if LIE_GLM53_BATCH_PREFILL
    if(s->mtp_checkpoint_active)return fail(e,LIE_INVALID,"GLM MTP accepted-prefix decision is pending");
    lie_status status=mtp_checkpoint_save(s,e);
    if(status!=LIE_OK)return status;
    status=prefill_batch(s,tokens,count,s->pending_logits,position_logits,NULL,
        target_hidden,0,e);
    if(status!=LIE_OK)return status;
    memcpy(s->mtp_pending_tokens,tokens,count*sizeof(*tokens));
    s->mtp_pending_count=(uint32_t)count;
    s->mtp_state_history_count=0;
    s->mtp_checkpoint_active=1;
    return LIE_OK;
#else
    (void)logits_bytes;(void)hidden_bytes;
    return fail(e,LIE_UNSUPPORTED,"GLM MTP target capture requires batched prefill");
#endif
}
lie_status lie_glm53_session_prefill_mtp_verify(lie_glm53_session *s,
    const int32_t *tokens,size_t count,int32_t *target_tokens,
    size_t target_token_capacity,float *target_hidden,size_t hidden_capacity,
    lie_error *e) {
    if(!s || !tokens || !count || !target_tokens || !target_hidden)
        return fail(e,LIE_INVALID,"Invalid GLM MTP verification input");
    if(!pthread_equal(s->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"Wrong GLM session calling thread");
    if(s->failed)return fail(e,LIE_BACKEND_FAILED,"GLM session is poisoned");
    if(!s->mtp_enabled)return fail(e,LIE_UNSUPPORTED,"GLM session was not admitted for MTP");
    if(count>LIE_GLM53_MTP_MAX_DRAFT)
        return fail(e,LIE_UNSUPPORTED,"GLM MTP target verification is limited to three proposals");
    if(target_token_capacity<count || hidden_capacity<count*4096)
        return fail(e,LIE_BUFFER_SMALL,"GLM MTP verification output is too small");
    const size_t hidden_bytes=count*4096*sizeof(float);
    uintptr_t token_begin=(uintptr_t)target_tokens,hidden_begin=(uintptr_t)target_hidden;
    if(token_begin>UINTPTR_MAX-count*sizeof(*target_tokens) ||
       hidden_begin>UINTPTR_MAX-hidden_bytes ||
       (token_begin<hidden_begin+hidden_bytes && hidden_begin<token_begin+count*sizeof(*target_tokens)))
        return fail(e,LIE_INVALID,"GLM MTP verification outputs overlap");
    if(count>s->context-s->position)return fail(e,LIE_RESOURCE_LIMIT,"GLM MTP verification exceeds context");
    for(size_t i=0;i<count;++i)if(tokens[i]<0 || tokens[i]>=154880)
        return fail(e,LIE_INVALID,"Invalid GLM MTP target token");
#if LIE_GLM53_BATCH_PREFILL
    if(s->mtp_checkpoint_active)return fail(e,LIE_INVALID,"GLM MTP accepted-prefix decision is pending");
    lie_status status=mtp_checkpoint_save(s,e);
    if(status!=LIE_OK)return status;
    status=prefill_batch(s,tokens,count,NULL,NULL,target_tokens,target_hidden,0,e);
    if(status!=LIE_OK)return status;
    memcpy(s->mtp_pending_tokens,tokens,count*sizeof(*tokens));
    s->mtp_pending_count=(uint32_t)count;
    s->mtp_state_history_count=(uint32_t)count;
    s->mtp_checkpoint_active=1;
    return LIE_OK;
#else
    return fail(e,LIE_UNSUPPORTED,"GLM MTP target verification requires batched prefill");
#endif
}
lie_status lie_glm53_session_mtp_commit_prefix(lie_glm53_session *s,
    uint32_t accepted,lie_error *e) {
    if(!s)return fail(e,LIE_INVALID,"Missing GLM MTP session");
    if(!pthread_equal(s->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"Wrong GLM session calling thread");
#if !LIE_GLM53_BATCH_PREFILL
    (void)accepted;
    return fail(e,LIE_UNSUPPORTED,"GLM MTP commit requires batched prefill");
#else
    if(s->failed)return fail(e,LIE_BACKEND_FAILED,"GLM session is poisoned");
    if(!s->mtp_enabled || !s->mtp_checkpoint_active || !s->mtp_pending_count)
        return fail(e,LIE_INVALID,"GLM MTP has no pending target-verification burst");
    if(accepted>s->mtp_pending_count)
        return fail(e,LIE_INVALID,"GLM MTP accepted prefix exceeds the verified burst");
    lie_status status=lie_gguf_payload_check_identity(s->payload,e);
    if(status!=LIE_OK) {s->failed=1;return status;}
    const int cancelled=atomic_load_explicit(&s->cancelled,memory_order_acquire);
    int restored_to_base=0;
    if(cancelled)accepted=0;
    if(accepted<s->mtp_pending_count) {
        if(s->mtp_state_history_count==s->mtp_pending_count) {
            status=mtp_checkpoint_restore_history(s,accepted,e);
            if(status!=LIE_OK)return status;
            restored_to_base=accepted==0;
        } else {
            status=mtp_checkpoint_restore(s,e);
            if(status!=LIE_OK)return status;
            restored_to_base=1;
            if(accepted) {
                status=prefill_batch(s,s->mtp_pending_tokens,accepted,
                    s->pending_logits,NULL,NULL,NULL,0,e);
                if(status==LIE_OK)restored_to_base=0;
            }
        }
    }
    if(status!=LIE_OK) {s->failed=1;return status;}
    status=lie_gguf_payload_check_identity(s->payload,e);
    if(status!=LIE_OK) {s->failed=1;return status;}
    if(atomic_load_explicit(&s->cancelled,memory_order_acquire)) {
        if(!restored_to_base) {
            status=mtp_checkpoint_restore(s,e);
            if(status!=LIE_OK)return status;
        }
        s->mtp_checkpoint_active=0;
        s->mtp_pending_count=0;
        s->mtp_state_history_count=0;
        return fail(e,LIE_CANCELLED,"GLM MTP burst cancelled before accepted-prefix publication");
    }
    s->mtp_checkpoint_active=0;
    s->mtp_pending_count=0;
    s->mtp_state_history_count=0;
    return LIE_OK;
#endif
}
lie_status lie_glm53_session_step(lie_glm53_session *s,int32_t token,
    float *logits,size_t capacity,lie_error *e) {
    return lie_glm53_session_step_phase(s,LIE_GLM53_PREFILL,token,logits,capacity,e);
}
