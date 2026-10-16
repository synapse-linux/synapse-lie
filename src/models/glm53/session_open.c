/* SPDX-License-Identifier: MIT */
#define _XOPEN_SOURCE 700
#include "session_state.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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
    if(status!=LIE_OK){s->failed=1;return status;}
    status=lie_gguf_payload_close_checked(&s->payload,e);
    if(status!=LIE_OK){s->failed=1;return status;}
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
    if(status!=LIE_OK) {
        lie_error cause={{0}},cleanup={{0}};if(e)cause=*e;
        lie_status closed=lie_glm53_session_close(&s,&cleanup);
        if(closed!=LIE_OK) {
            *out=s;
            if(e)snprintf(e->message,sizeof(e->message),"%.110s; cleanup: %.120s",cause.message,cleanup.message);
            return LIE_BACKEND_FAILED;
        }
        return status;
    }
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
