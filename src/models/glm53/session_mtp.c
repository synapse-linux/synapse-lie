/* SPDX-License-Identifier: MIT */
/* MTP predictor, target capture and accepted-prefix reconciliation for the
 * owned GLM session. The one-token and batched numerical graphs remain in
 * their respective session translation units. */
#include "session_ops.h"
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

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
    if(status==LIE_OK)status=lie_glm53_session_matrix(s,45,LIE_GLM53_NEXTN_EH_PROJ,
        s->collapsed,s->flat,0,e);
    if(status==LIE_OK)status=lie_glm53_gpu_copy(s->gpu,s->hc[0],s->collapsed,
        hidden_bytes,e);
    if(status==LIE_OK)status=lie_glm53_gpu_rms(s->gpu,s->norm,s->hc[0],
        s->weights[45][LIE_GLM53_ATTN_NORM],4096,1e-5f,e);
    if(status==LIE_OK)status=lie_glm53_session_dsa_state(s,45,s->mtp_latent,s->mtp_pool,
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
    if(status==LIE_OK)status=lie_glm53_session_feed_forward(s,45,e);
    if(status==LIE_OK)status=lie_glm53_gpu_add(s->gpu,s->hc[2],s->hc[1],
        s->ffn,4096,1,e);
    if(status==LIE_OK)status=lie_glm53_gpu_rms(s->gpu,s->norm,s->hc[2],
        s->weights[45][LIE_GLM53_NEXTN_SHARED_HEAD_NORM],4096,1e-5f,e);
    if(status==LIE_OK)status=lie_glm53_gpu_round_half(s->gpu,s->norm,4096,e);
    if(status==LIE_OK)status=lie_glm53_session_matrix(s,LIE_GLM53_GLOBAL_LAYER,LIE_GLM53_OUTPUT,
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
    if(status==LIE_OK)status=lie_glm53_session_mtp_prime_batch(s,s->mtp_position,(uint32_t)count,e);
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
    status=lie_glm53_session_prefill_batch(s,tokens,count,s->pending_logits,position_logits,NULL,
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
    status=lie_glm53_session_prefill_batch(s,tokens,count,NULL,NULL,target_tokens,target_hidden,0,e);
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
                status=lie_glm53_session_prefill_batch(s,s->mtp_pending_tokens,accepted,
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
