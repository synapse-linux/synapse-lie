/* SPDX-License-Identifier: MIT */
/* Existing C17 core executor binding. Transport and scheduling stay in lie_core. */
#define _POSIX_C_SOURCE 200809L
#include "lie/executor.h"
#include "lie/cuda_qwen4exp_admission.h"
#include "lie/qwen_gguf_tokenizer.h"
#include "lie/qwen_chat.h"
#include "lie/cuda_qwen_checkpoint.h"
#include "lie/state.h"
#include "lie/store.h"
#include <cuda_runtime_api.h>
#include <errno.h>
#include <math.h>
#include <poll.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define MIB UINT64_C(1048576)
struct lie_model {
    pthread_t owner;
    lie_gguf_file *file;
    lie_qwen4exp_gguf *model;
    lie_qwen_gguf_tokenizer *tokenizer;
    lie_cuda_qwen4exp_admission plan;
    lie_cuda_qwen4exp_resources *resources;
    lie_cuda_qwen4exp_resources_view view;
    struct lie_sequence *sequence;
    uint64_t state_domain;
    uint32_t closing,failed;
};
struct lie_sequence {
    lie_model *model;
    lie_cuda_qwen4exp_runtime *runtime;
    int32_t *prefix;
    size_t count;
    uint32_t prefill_chunk;
    unsigned char cache_scope[32];
    lie_generation_options generation;
    atomic_bool cancelled;
    uint32_t started,ready,emitted,stopped;
    lie_eos_policy eos;
    int32_t last,terminal,forced;
};
static atomic_uint_fast64_t next_state_domain=1;
static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static lie_status owner(lie_model *m,lie_error *e) {
    if(!m)return fail(e,LIE_INVALID,"Missing CUDA model owner");
    if(!pthread_equal(m->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Wrong CUDA model owner");
    return LIE_OK;
}
static lie_status usable(lie_model *m,lie_error *e) {
    lie_status s=owner(m,e);if(s!=LIE_OK)return s;
    return m->failed||m->closing?fail(e,LIE_BACKEND_FAILED,"CUDA model is failed or closing"):LIE_OK;
}
static lie_status checked(lie_model *m,lie_status s) {
    if(s==LIE_BACKEND_FAILED)m->failed=1;
    return s;
}
static uint64_t now_ms(void) {
    struct timespec t;clock_gettime(CLOCK_MONOTONIC,&t);
    return (uint64_t)t.tv_sec*1000u+(uint64_t)t.tv_nsec/1000000u;
}
/* Same completed-call ABI as the other providers. The runtime retains its
 * nonblocking SSD/GPU progression on this existing core worker. */
static lie_status drive(lie_sequence *q,lie_error *e) {
    const uint64_t deadline=now_ms()+600000u;
    for(;;) {
        lie_status s=lie_cuda_qwen4exp_runtime_io_drain(q->runtime,e);
        uint32_t ready=0;
        if(s==LIE_OK)s=lie_cuda_qwen4exp_runtime_advance(q->runtime,&ready,e);
        if(s!=LIE_OK)return checked(q->model,s);
        if(ready){q->ready=1;return LIE_OK;}
        if(now_ms()>=deadline)return checked(q->model,fail(e,LIE_BACKEND_FAILED,"CUDA inference completion timeout"));
        lie_cuda_qwen4exp_runtime_status state;
        s=lie_cuda_qwen4exp_runtime_snapshot(q->runtime,&state,e);
        if(s!=LIE_OK)return checked(q->model,s);
        if(state.phase==LIE_QWEN4EXP_RUNTIME_PLE_ADMISSION||state.phase==LIE_QWEN4EXP_RUNTIME_PLE_IO) {
            struct pollfd fds[2]={{lie_cuda_qwen4exp_runtime_io_fd(q->runtime,0),POLLIN,0},
                {lie_cuda_qwen4exp_runtime_io_fd(q->runtime,1),POLLIN,0}};
            if(poll(fds,2,50)<0&&errno!=EINTR)return checked(q->model,fail(e,LIE_BACKEND_FAILED,"CUDA inference I/O wait failed"));
        } else {struct timespec delay={0,200000};nanosleep(&delay,NULL);}
    }
}
const char *lie_backend_name(void){return "qwen4exp-cuda";}
const char *lie_backend_ownership(void){return "lie-owned-c17-cuda";}
const char *lie_backend_dense_sampling(void){return "lie-cuda-bf16";}
const char *lie_backend_source_pin(void){return "ds4:31a4f814eb0c1c653d5ca1a3ca9e68ffa6aac29e";}
lie_status lie_backend_open_batch(const char *path,const lie_model_options *o,uint32_t width,lie_model **out,lie_error *e) {
    if(!path||!o||!out||*out||o->abi_version!=LIE_EXECUTOR_ABI||o->struct_bytes!=sizeof(*o))
        return fail(e,LIE_INVALID,"Invalid CUDA executor admission");
    if(width!=1||o->rope_profile!=LIE_ROPE_NATIVE)
        return fail(e,LIE_UNSUPPORTED,"CUDA executor currently exposes one native-RoPE sequence");
    lie_model *m=calloc(1,sizeof(*m));if(!m)return LIE_RESOURCE_LIMIT;
    m->state_domain=atomic_fetch_add(&next_state_domain,1);
    if(!m->state_domain){free(m);return fail(e,LIE_RESOURCE_LIMIT,"CUDA state domain exhausted");}
    m->owner=pthread_self();*out=m;
    lie_status s=lie_gguf_open(path,&m->file,e);
    if(s==LIE_OK)s=lie_qwen4exp_gguf_q2_open(m->file,&m->model,e);
    if(s!=LIE_OK){m->failed=1;return s;}
    const lie_qwen4exp_config *cfg=lie_qwen4exp_gguf_config(m->model);
    const uint64_t cells=cfg->vocabulary;
    lie_cuda_qwen4exp_admission_options a={
        .context=o->context_tokens,.chunk=o->prefill_chunk_tokens,.sessions=1,.kv_bits=8,
        .io_workers=64,.expert_decode_grouped=1,.shared_expert_fusion=2,
        .gdn_projection_fusion=3,.qsa_projection_fusion=3,.ple_read_ahead=1,
        .packed_gate_up_prefill=1,.packed_down_prefill=1,.packed_expert_decode=3,
        .packed_dense_decode=1,.fp8_prefill_budget=4096u*MIB,
        .sampler_device_budget=32u*MIB+cells*192u,
        .sampler_pinned_budget=8u*MIB+cells*48u,
        .sampler_metadata_budget=8u*MIB+cells*16u,
        .client_host_bytes=256u*MIB+(uint64_t)o->context_tokens*sizeof(int32_t)};
    s=lie_cuda_qwen4exp_admit(m->model,&a,getenv("TENSORFOLD_MEMORY_RESERVE_GIB"),&m->plan,e);
    if(s==LIE_OK)s=lie_qwen_gguf_tokenizer_create(m->file,256u*MIB,&m->tokenizer,e);
    if(s==LIE_OK)s=lie_cuda_qwen4exp_resources_create(m->model,&m->plan.resources,&m->resources,e);
    if(s==LIE_OK)s=lie_cuda_qwen4exp_resources_borrow(m->resources,&m->view,e);
    if(s!=LIE_OK)m->failed=1;
    return s;
}
lie_status lie_backend_open(const char *p,const lie_model_options *o,lie_model **m,lie_error *e) {
    return lie_backend_open_batch(p,o,1,m,e);
}
lie_status lie_model_get_info(lie_model *m,lie_model_info *out,lie_error *e) {
    lie_status s=usable(m,e);if(s!=LIE_OK)return s;
    if(!out)return LIE_INVALID;
    *out=(lie_model_info){.abi_version=LIE_EXECUTOR_ABI,.context_tokens=m->plan.resolved.context,
        .vocab_tokens=lie_qwen4exp_gguf_config(m->model)->vocabulary,.prefill_capacity=m->plan.resolved.chunk,
        .native_batch_capacity=1,.weights_bytes=m->plan.weights.resident_bytes,
        .session_bytes=m->plan.state.device_bytes,.deferred_workspace_bytes=m->plan.resolved.workspace_budget};
    return LIE_OK;
}
lie_status lie_model_close(lie_model **p,lie_error *e) {
    if(!p||!*p)return LIE_INVALID;
    lie_model *m=*p;lie_status s=owner(m,e);if(s!=LIE_OK)return s;
    if(m->sequence)return fail(e,LIE_INVALID,"Close the active sequence before its model");
    m->closing=1;const uint64_t deadline=now_ms()+60000u;
    while(m->resources) {
        s=lie_cuda_qwen4exp_resources_retire_step(&m->resources,e);if(s!=LIE_OK)return s;
        if(!m->resources)break;
        if(now_ms()>=deadline)return fail(e,LIE_BACKEND_FAILED,"CUDA model retirement timeout");
        struct pollfd fd={lie_cuda_qwen4exp_resources_fd(m->resources),POLLIN,0};
        if(poll(&fd,1,50)<0&&errno!=EINTR)return LIE_BACKEND_FAILED;
    }
    lie_qwen_gguf_tokenizer_close(&m->tokenizer);lie_qwen4exp_gguf_close(&m->model);
    lie_gguf_close(&m->file);free(m);*p=NULL;return LIE_OK;
}
lie_status lie_model_tokenize_literal(lie_model *m,const char *p,size_t n,int32_t *out,size_t cap,size_t *required,lie_error *e) {
    lie_status s=usable(m,e);if(s!=LIE_OK)return s;
    return lie_qwen_gguf_tokenizer_encode(m->tokenizer,p,n,0,out,cap,required,e);
}
lie_status lie_model_tokenize(lie_model *m,const char *p,size_t n,int32_t *out,size_t cap,size_t *required,lie_error *e) {
    return lie_model_tokenize_literal(m,p,n,out,cap,required,e);
}
lie_status lie_model_token_text(lie_model *m,int32_t t,char *out,size_t cap,size_t *required,lie_error *e) {
    lie_status s=usable(m,e);if(s!=LIE_OK)return s;
    return lie_qwen_gguf_tokenizer_piece(m->tokenizer,t,out,cap,required,e);
}
lie_status lie_model_token_is_stop(lie_model *m,int32_t t,uint32_t *out,lie_error *e) {
    lie_status s=usable(m,e);if(s!=LIE_OK)return s;
    uint32_t control;return lie_qwen_gguf_tokenizer_flags(m->tokenizer,t,&control,out,e);
}
lie_status lie_model_token_is_control(lie_model *m,int32_t t,uint32_t *out,lie_error *e) {
    lie_status s=usable(m,e);if(s!=LIE_OK)return s;
    uint32_t stop;return lie_qwen_gguf_tokenizer_flags(m->tokenizer,t,out,&stop,e);
}
lie_status lie_model_get_reasoning_format(lie_model *m,lie_reasoning_format *out,lie_error *e) {
    lie_status s=usable(m,e);if(s!=LIE_OK)return s;
    if(!out)return LIE_INVALID;
    *out=*lie_qwen_reasoning_format();return LIE_OK;
}
lie_status lie_model_reasoning_close_tokens(lie_model *m,int32_t *out,size_t cap,size_t *required,lie_error *e) {
    lie_status s=usable(m,e);if(s!=LIE_OK)return s;
    const char *p=lie_qwen_reasoning_close_text();
    return lie_qwen_gguf_tokenizer_encode(m->tokenizer,p,strlen(p),1,out,cap,required,e);
}
lie_status lie_sequence_create(lie_model *m,lie_sequence **out,lie_error *e) {
    lie_status s=usable(m,e);if(s!=LIE_OK)return s;
    if(!out||*out)return LIE_INVALID;
    if(m->sequence)return fail(e,LIE_RESOURCE_LIMIT,"CUDA executor sequence capacity is occupied");
    lie_sequence *q=calloc(1,sizeof(*q));if(!q)return LIE_RESOURCE_LIMIT;
    q->prefix=calloc(m->plan.resolved.context,sizeof(*q->prefix));
    if(!q->prefix){free(q);return LIE_RESOURCE_LIMIT;}
    q->model=m;q->terminal=q->forced=-1;atomic_init(&q->cancelled,0);
    q->prefill_chunk=m->plan.resolved.chunk;
    q->generation=(lie_generation_options){.abi_version=LIE_GENERATION_ABI,.struct_bytes=sizeof(q->generation),.top_p=1,.seed=0};
    m->sequence=q;*out=q;return LIE_OK;
}
lie_status lie_sequence_configure(lie_sequence *q,const lie_generation_options *o,lie_error *e) {
    lie_status s=q?usable(q->model,e):LIE_INVALID;if(s!=LIE_OK)return s;
    if(!o||q->started||o->abi_version!=LIE_GENERATION_ABI||o->struct_bytes!=sizeof(*o)||
       !isfinite(o->temperature)||o->temperature<0||!isfinite(o->top_p)||o->top_p<0||o->top_p>1||
       !isfinite(o->min_p)||o->min_p<0||o->min_p>1||o->top_k<0)return LIE_INVALID;
    lie_penalty_options penalties;
    if(!lie_penalty_options_resolve(NULL,&o->penalties,&penalties))return LIE_INVALID;
    /* The core materializes all default fields before dispatch. Presence of
     * a field is not an active transform: neutral resolved policies are valid. */
    if(o->frequency_penalty||o->presence_penalty||o->logit_bias_count||o->logprobs||o->top_logprobs||
       penalties.repeat_penalty!=1.0f||lie_dry_enabled(&penalties.dry))
        return fail(e,LIE_UNSUPPORTED,"CUDA executor penalty, bias and logprob bindings are not available");
    q->generation=*o;return LIE_OK;
}
lie_status lie_sequence_configure_prefill(lie_sequence *q,uint32_t chunk,const unsigned char scope[32],lie_error *e) {
    lie_status s=q?usable(q->model,e):LIE_INVALID;if(s!=LIE_OK)return s;
    if(q->started||!chunk||chunk>q->model->plan.resolved.chunk)return LIE_INVALID;
    q->prefill_chunk=chunk;
    if(scope)memcpy(q->cache_scope,scope,sizeof(q->cache_scope));
    else memset(q->cache_scope,0,sizeof(q->cache_scope));
    return LIE_OK;
}
lie_status lie_sequence_set_eos_policy(lie_sequence *q,lie_eos_policy p,lie_error *e) {
    lie_status s=q?usable(q->model,e):LIE_INVALID;if(s!=LIE_OK)return s;
    if(q->started||(p!=LIE_EOS_STOP&&p!=LIE_EOS_IGNORE))return LIE_INVALID;
    q->eos=p;return LIE_OK;
}
static lie_status start(lie_sequence *q,lie_error *e) {
    lie_model *m=q->model;
    lie_status s=lie_cuda_qwen4exp_runtime_create(m->model,m->view.weights,m->view.table,m->view.io,
        m->view.memory,&m->plan.runtime,&q->runtime,e);
    q->started=1;
    if(s!=LIE_OK){m->failed=1;return s;}
    if(q->generation.temperature>0) {
        lie_cuda_qwen4exp_sampling_options o={.device_budget_bytes=m->plan.resolved.sampler_device_budget,
            .pinned_budget_bytes=m->plan.resolved.sampler_pinned_budget,.metadata_budget_bytes=m->plan.resolved.sampler_metadata_budget};
        o.sampling.present=1;o.sampling.options.temperature=q->generation.temperature;
        o.sampling.options.top_k=(uint32_t)q->generation.top_k;o.sampling.options.top_p=q->generation.top_p;
        o.sampling.options.seed=q->generation.seed<0?now_ms():(uint64_t)q->generation.seed;o.sampling.min_p=q->generation.min_p;
        s=lie_cuda_qwen4exp_runtime_sampling_configure(q->runtime,&o,e);
        if(s!=LIE_OK)m->failed=1;
    }
    return s;
}
lie_status lie_sequence_prefill(lie_sequence *q,const int32_t *tokens,size_t n,lie_error *e) {
    lie_status s=q?usable(q->model,e):LIE_INVALID;if(s!=LIE_OK)return s;
    if(atomic_load(&q->cancelled))return LIE_CANCELLED;
    if(!tokens||q->emitted||n<=q->count||n>q->model->plan.resolved.context||n-q->count>q->model->plan.resolved.chunk||
       (q->count&&memcmp(tokens,q->prefix,q->count*sizeof(*tokens))))return LIE_INVALID;
    const uint32_t vocab=lie_qwen4exp_gguf_config(q->model->model)->vocabulary;
    for(size_t i=q->count;i<n;++i)if(tokens[i]<0||(uint32_t)tokens[i]>=vocab)return LIE_INVALID;
    if(!q->started)s=start(q,e);
    if(s==LIE_OK&&q->ready){s=lie_cuda_qwen4exp_runtime_logits_discard(q->runtime,e);if(s==LIE_OK)q->ready=0;}
    if(s==LIE_OK)s=lie_cuda_qwen4exp_runtime_begin_slot_window(q->runtime,0,tokens+q->count,(uint32_t)(n-q->count),LIE_CUDA_QMM_PREFILL,1,e);
    if(s==LIE_OK)s=drive(q,e);
    if(s!=LIE_OK)return checked(q->model,s);
    memcpy(q->prefix,tokens,n*sizeof(*tokens));q->count=n;
    return atomic_load(&q->cancelled)?LIE_CANCELLED:LIE_OK;
}
lie_status lie_sequence_decode(lie_sequence *q,lie_decode_result *out,lie_error *e) {
    lie_status s=q?usable(q->model,e):LIE_INVALID;if(s!=LIE_OK)return s;
    if(!out||!q->count||q->stopped||q->count>=q->model->plan.resolved.context)return LIE_INVALID;
    if(atomic_load(&q->cancelled))return LIE_CANCELLED;
    if(!q->ready) {
        s=lie_cuda_qwen4exp_runtime_begin_slot_window(q->runtime,0,&q->last,1,LIE_CUDA_QMM_DECODE,1,e);
        if(s==LIE_OK)s=drive(q,e);
        if(s!=LIE_OK)return checked(q->model,s);
    }
    int32_t token=-1;
    if(q->forced>=0){token=q->forced;s=lie_cuda_qwen4exp_runtime_logits_discard(q->runtime,e);}
    else if(q->generation.temperature==0)s=lie_cuda_qwen4exp_runtime_argmax(q->runtime,&token,e);
    else {
        s=lie_cuda_qwen4exp_runtime_sampling_begin(q->runtime,e);
        const uint64_t deadline=now_ms()+60000u;
        while(s==LIE_OK) {
            uint32_t ready=0;s=lie_cuda_qwen4exp_runtime_sampling_advance(q->runtime,&ready,&token,e);
            if(s!=LIE_OK||ready)break;
            if(now_ms()>=deadline){s=fail(e,LIE_BACKEND_FAILED,"CUDA sampling timeout");break;}
            struct pollfd fds[2]={{lie_cuda_qwen4exp_runtime_sampling_fd(q->runtime,0),POLLIN,0},
                {lie_cuda_qwen4exp_runtime_sampling_fd(q->runtime,1),POLLIN,0}};
            if(poll(fds,2,50)<0&&errno!=EINTR){s=LIE_BACKEND_FAILED;break;}
        }
    }
    if(s!=LIE_OK)return checked(q->model,s);
    q->ready=0;q->forced=-1;
    if(atomic_load(&q->cancelled))return LIE_CANCELLED;
    uint32_t stop=0;s=lie_model_token_is_stop(q->model,token,&stop,e);if(s!=LIE_OK)return s;
    if(stop&&q->eos==LIE_EOS_STOP){q->stopped=1;q->terminal=token;*out=(lie_decode_result){.token=token,.stop=1,.position=(uint32_t)q->count};}
    else {q->last=token;q->prefix[q->count++]=token;q->emitted++;*out=(lie_decode_result){.token=token,.emitted=1,.position=(uint32_t)q->count};}
    return LIE_OK;
}
lie_status lie_sequences_decode(lie_sequence *const *rows,size_t n,lie_decode_outcome *out,lie_error *e) {
    if(!rows||!out||n!=1)return LIE_INVALID;
    lie_decode_outcome result={0};result.status=lie_sequence_decode(rows[0],&result.result,e);
    if(result.status!=LIE_OK&&result.status!=LIE_CANCELLED)return result.status;
    *out=result;return LIE_OK;
}
lie_status lie_sequence_force_next_token(lie_sequence *q,int32_t t,lie_error *e) {
    lie_status s=q?usable(q->model,e):LIE_INVALID;if(s!=LIE_OK)return s;
    if(!q->count||q->stopped||t<0||(uint32_t)t>=lie_qwen4exp_gguf_config(q->model->model)->vocabulary)return LIE_INVALID;
    q->forced=t;return LIE_OK;
}
lie_status lie_sequence_terminal_token(lie_sequence *q,int32_t *out,lie_error *e) {
    lie_status s=q?owner(q->model,e):LIE_INVALID;if(s!=LIE_OK)return s;
    if(!out)return LIE_INVALID;
    *out=q->terminal;return LIE_OK;
}
lie_status lie_sequence_logits(lie_sequence *q,float *out,size_t capacity,
                               size_t *required,lie_error *e) {
    lie_status s=q?usable(q->model,e):LIE_INVALID;if(s!=LIE_OK)return s;
    if(!required)return fail(e,LIE_INVALID,"Missing CUDA logits length destination");
    const size_t count=lie_qwen4exp_gguf_config(q->model->model)->vocabulary;
    *required=count;
    if(!out||capacity<count)return fail(e,LIE_BUFFER_SMALL,"CUDA logits destination is too small");
    if(!q->runtime||!q->count||q->stopped)
        return fail(e,LIE_INVALID,"CUDA sequence has no next-token logits");
    if(atomic_load(&q->cancelled))return LIE_CANCELLED;
    if(!q->ready) {
        if(q->count>=q->model->plan.resolved.context)
            return fail(e,LIE_RESOURCE_LIMIT,"CUDA sequence has reached its context limit");
        s=lie_cuda_qwen4exp_runtime_begin_slot_window(q->runtime,0,&q->last,1,
            LIE_CUDA_QMM_DECODE,1,e);
        if(s==LIE_OK)s=drive(q,e);
        if(s!=LIE_OK)return checked(q->model,s);
    }
    /* The checkpoint reader converts the native BF16 head row to exact F32
     * and leaves READY intact. Decode can still consume these same logits. */
    return checked(q->model,lie_cuda_qwen4exp_runtime_checkpoint_logits_read(
        q->runtime,out,count,e));
}
void lie_sequence_cancel(lie_sequence *q){if(q)atomic_store(&q->cancelled,1);}
lie_status lie_sequence_close(lie_sequence **ptr,lie_error *e) {
    if(!ptr||!*ptr)return LIE_INVALID;
    lie_sequence *q=*ptr;lie_status s=owner(q->model,e);if(s!=LIE_OK)return s;
    const uint64_t deadline=now_ms()+60000u;
    while(q->runtime) {
        s=lie_cuda_qwen4exp_runtime_io_drain(q->runtime,e);if(s!=LIE_OK)return s;
        s=lie_cuda_qwen4exp_runtime_close(&q->runtime,e);
        if(s==LIE_OK)break;
        if(s!=LIE_INVALID||now_ms()>=deadline)return s;
        struct pollfd fds[2]={{lie_cuda_qwen4exp_runtime_io_fd(q->runtime,0),POLLIN,0},
            {lie_cuda_qwen4exp_runtime_io_fd(q->runtime,1),POLLIN,0}};
        if(poll(fds,2,50)<0&&errno!=EINTR)return LIE_BACKEND_FAILED;
    }
    q->model->sequence=NULL;free(q->prefix);free(q);*ptr=NULL;return LIE_OK;
}

int lie_backend_prefix_state_supported(void) { return 1; }
const char *lie_backend_state_format(void) { return "qwen4exp-cuda-aligned-v2"; }

lie_status lie_model_state_identity(lie_model *m,lie_state_identity *id,
                                    uint64_t *domain,lie_error *e) {
    lie_status s=usable(m,e);if(s!=LIE_OK)return s;
    if(!id||!domain)return LIE_INVALID;
    s=lie_gguf_file_check(m->file,e);if(s!=LIE_OK)return s;
    int device=-1,runtime=0,driver=0;
    struct cudaDeviceProp prop={0};
    if(cudaGetDevice(&device)!=cudaSuccess||
       cudaGetDeviceProperties(&prop,device)!=cudaSuccess||
       cudaRuntimeGetVersion(&runtime)!=cudaSuccess||
       cudaDriverGetVersion(&driver)!=cudaSuccess)
        return fail(e,LIE_BACKEND_FAILED,"Cannot identify CUDA checkpoint device");
    char uuid[sizeof(prop.uuid.bytes)*2u+1u];
    for(size_t i=0;i<sizeof(prop.uuid.bytes);++i)
        snprintf(uuid+2u*i,3u,"%02x",(unsigned char)prop.uuid.bytes[i]);
    char policy[512];
    /* The prefill arithmetic is part of a persistent prefix's identity.
     * Keep checkpoints from different shared/packed/FP8 policies separate. */
    int n=snprintf(policy,sizeof(policy),
        "lie-qwen4exp-cuda-aligned-v2/prefill-only/kv8/ctx=%u/chunk=%u/"
        "gpu=%s/cc=%d.%d/runtime=%d/driver=%d/"
        "gdn=%u/qsa=%u/packed-expert=%u/dense=%u/"
        "shared=%u/packed-gu=%u/packed-down=%u/fp8-budget=%llu",
        m->plan.resolved.context,m->plan.resolved.chunk,uuid,
        prop.major,prop.minor,runtime,driver,
        m->plan.runtime.gdn_projection_fusion,
        m->plan.runtime.qsa_projection_fusion,
        m->plan.runtime.packed_expert_decode,
        m->plan.resolved.packed_dense_decode,
        m->plan.runtime.shared_expert_fusion,
        m->plan.runtime.packed_gate_up_prefill,
        m->plan.runtime.packed_down_prefill,
        (unsigned long long)m->plan.resolved.fp8_prefill_budget);
    if(n<0||(size_t)n>=sizeof(policy))return LIE_RESOURCE_LIMIT;
    int fd=lie_gguf_file_fd(m->file);
    if(fd<0)return LIE_INVALID;
    s=lie_state_identity_files(&fd,1,policy,id,e);
    if(s==LIE_OK)*domain=m->state_domain;
    return s;
}

static const lie_state_section *state_part(const lie_state_layout *l,uint32_t role) {
    for(uint32_t i=0;i<l->section_count;++i)
        if(l->sections[i].role==role&&l->sections[i].layer==0u)
            return &l->sections[i];
    return NULL;
}
static lie_status state_description(lie_sequence *q,uint32_t count,
    lie_state_layout *out,lie_error *e) {
    lie_qwen_mlx_config cfg={0};
    lie_status s=lie_qwen4exp_state_config(q->model->model,&cfg,e);
    if(s!=LIE_OK)return s;
    lie_state_layout l={.abi_version=LIE_STATE_ABI,
        .representation_version=LIE_CUDA_QWEN_CHECKPOINT_VERSION,
        .token_count=count,.context_tokens=q->model->plan.resolved.context,
        .prefill_chunk=q->prefill_chunk,.domain=q->model->state_domain,
        .format=LIE_STATE_ALIGNED};
    l.model_data[0]=8u;l.model_data[1]=cfg.layers;
    if(!lie_state_add(&l,LIE_STATE_TOKENS,0,LIE_STATE_I32,1,
                      (uint64_t[]){count})||
       !lie_state_add(&l,LIE_STATE_LOGITS,0,LIE_STATE_F32,1,
                      (uint64_t[]){cfg.vocab})||
       !lie_state_add(&l,LIE_STATE_CACHE_SCOPE,0,LIE_STATE_U8,1,
                      (uint64_t[]){32u}))
        return fail(e,LIE_RESOURCE_LIMIT,"CUDA checkpoint metadata section limit");
    s=lie_cuda_qwen_checkpoint_extend(&l,&cfg,8u,e);
    if(s!=LIE_OK)return s;
    uint64_t bytes=0;
    if(!lie_state_validate(&l,&bytes))
        return fail(e,LIE_BACKEND_FAILED,"Invalid CUDA Qwen checkpoint layout");
    *out=l;return LIE_OK;
}
lie_status lie_sequence_state_describe(lie_sequence *q,
    const lie_state_layout *source,lie_state_layout *out,lie_error *e) {
    lie_status s=q?usable(q->model,e):LIE_INVALID;if(s!=LIE_OK)return s;
    if(!out||atomic_load(&q->cancelled))return LIE_INVALID;
    uint32_t count=0;
    if(source) {
        if(q->started||q->count||q->stopped||
           source->token_count>q->model->plan.resolved.context)
            return fail(e,LIE_INVALID,"CUDA checkpoint destination is not empty");
        count=source->token_count;
    } else {
        if(!q->runtime||!q->ready||q->emitted||!q->count)
            return fail(e,LIE_UNSUPPORTED,"CUDA checkpoint requires completed prompt prefill");
        lie_cuda_qwen4exp_runtime_status runtime={0};
        s=lie_cuda_qwen4exp_runtime_snapshot(q->runtime,&runtime,e);
        if(s!=LIE_OK)return s;
        if(runtime.phase!=LIE_QWEN4EXP_RUNTIME_READY||
           runtime.state.phase!=LIE_QWEN_STATE_IDLE||
           runtime.state.position!=q->count)
            return fail(e,LIE_UNSUPPORTED,"CUDA checkpoint frontier is not retired");
        count=(uint32_t)q->count;
    }
    if(!count)return LIE_INVALID;
    lie_state_layout candidate={0};
    s=state_description(q,count,&candidate,e);if(s!=LIE_OK)return s;
    if(source&&!lie_state_layout_equal(source,&candidate))
        return fail(e,LIE_INVALID,"Foreign CUDA Qwen checkpoint layout");
    *out=candidate;return LIE_OK;
}
lie_status lie_sequence_state_read(lie_sequence *q,
    const lie_state_layout *l,void *payload,size_t bytes,lie_error *e) {
    lie_state_layout expected={0};
    lie_status s=lie_sequence_state_describe(q,NULL,&expected,e);
    uint64_t required=0;
    if(s!=LIE_OK)return s;
    if(!payload||!l||!lie_state_validate(l,&required)||bytes!=required||
       !lie_state_layout_equal(l,&expected))return LIE_INVALID;
    const lie_state_section *tokens=state_part(l,LIE_STATE_TOKENS),
        *logits=state_part(l,LIE_STATE_LOGITS),
        *scope=state_part(l,LIE_STATE_CACHE_SCOPE);
    if(!tokens||!logits||!scope)return LIE_INVALID;
    memcpy((char*)payload+tokens->offset,q->prefix,tokens->bytes);
    memcpy((char*)payload+scope->offset,q->cache_scope,scope->bytes);
    lie_cuda_qwen_state *state=NULL;
    s=lie_cuda_qwen4exp_runtime_checkpoint_state(q->runtime,&state,e);
    if(s==LIE_OK)s=lie_cuda_qwen_checkpoint_read(state,l,payload,bytes,e);
    if(s==LIE_OK)s=lie_cuda_qwen4exp_runtime_checkpoint_logits_read(q->runtime,
        (float*)((char*)payload+logits->offset),logits->shape[0],e);
    return checked(q->model,s);
}
lie_status lie_sequence_state_write(lie_sequence *q,
    const lie_state_layout *l,const void *payload,size_t bytes,lie_error *e) {
    lie_state_layout expected={0};
    lie_status s=lie_sequence_state_describe(q,l,&expected,e);
    uint64_t required=0;
    if(s!=LIE_OK)return s;
    if(!payload||!lie_state_validate(l,&required)||bytes!=required)return LIE_INVALID;
    const lie_state_section *tokens=state_part(l,LIE_STATE_TOKENS),
        *logits=state_part(l,LIE_STATE_LOGITS),
        *scope=state_part(l,LIE_STATE_CACHE_SCOPE);
    if(!tokens||!logits||!scope||
       memcmp((const char*)payload+scope->offset,q->cache_scope,32u))
        return fail(e,LIE_INVALID,"CUDA checkpoint semantic scope mismatch");
    const int32_t *ids=(const int32_t*)((const char*)payload+tokens->offset);
    uint32_t vocab=lie_qwen4exp_gguf_config(q->model->model)->vocabulary;
    for(uint32_t i=0;i<l->token_count;++i)
        if(ids[i]<0||(uint32_t)ids[i]>=vocab)return LIE_INVALID;
    s=start(q,e);
    lie_cuda_qwen_state *state=NULL;
    if(s==LIE_OK)s=lie_cuda_qwen4exp_runtime_checkpoint_state(q->runtime,&state,e);
    if(s==LIE_OK)s=lie_cuda_qwen_state_cache_ensure(state,l->token_count,e);
    if(s==LIE_OK)s=lie_cuda_qwen_checkpoint_write(state,l,payload,bytes,e);
    if(s==LIE_OK)s=lie_cuda_qwen4exp_runtime_checkpoint_logits_write(q->runtime,
        (const float*)((const char*)payload+logits->offset),logits->shape[0],e);
    if(s!=LIE_OK){q->model->failed=1;return s;}
    memcpy(q->prefix,ids,tokens->bytes);q->count=l->token_count;q->ready=1u;
    return LIE_OK;
}
lie_status lie_model_chat_tokens_ex(lie_model *m,const lie_chat_template *chat,int32_t *out,size_t capacity,size_t *required,lie_error *e) {
    lie_status s=usable(m,e);if(s!=LIE_OK)return s;
    if(!required||(!out&&capacity))return LIE_INVALID;
    lie_qwen_chat_options options;lie_qwen_chat_options_init(&options);
    options.context_tokens=m->plan.resolved.context;
    size_t bytes=0,count=0;
    s=lie_qwen_chat_render_spans(chat,&options,NULL,0,&bytes,NULL,0,&count,e);
    if(s!=LIE_BUFFER_SMALL&&s!=LIE_OK)return s;
    char *text=malloc(bytes+1u);lie_prompt_span *spans=calloc(count?count:1,sizeof(*spans));
    if(!text||!spans){free(text);free(spans);return LIE_RESOURCE_LIMIT;}
    s=lie_qwen_chat_render_spans(chat,&options,text,bytes+1u,&bytes,spans,count,&count,e);
    if(s==LIE_OK)s=lie_qwen_gguf_tokenizer_prompt(m->tokenizer,text,bytes,spans,count,out,capacity,required,e);
    free(text);free(spans);return s;
}
lie_status lie_model_chat_tokens(lie_model *m,const lie_chat_message *messages,size_t count,int32_t *out,size_t capacity,size_t *required,lie_error *e) {
    lie_chat_template chat={.messages=messages,.count=count};
    return lie_model_chat_tokens_ex(m,&chat,out,capacity,required,e);
}
lie_status lie_model_chat_anchor(lie_model *m,const int32_t *tokens,size_t n,size_t *out,lie_error *e) {
    lie_status s=usable(m,e);if(s!=LIE_OK)return s;
    if(!tokens||!n||!out)return LIE_INVALID;
    static const char marker[]="<|im_start|>assistant\n";
    int32_t ids[16];size_t count=0;
    s=lie_qwen_gguf_tokenizer_encode(m->tokenizer,marker,sizeof(marker)-1u,
                                     1u,ids,16u,&count,e);
    if(s!=LIE_OK)return s;
    *out=0;
    /* Only the open assistant header at the prompt end is a stable anchor.
     * A completed historical assistant message may merge its first text
     * tokens differently from this bare header. Its preceding boundary is
     * safe to reuse across the next turn. */
    if(count&&count<n&&!memcmp(tokens+n-count,ids,count*sizeof(*ids)))
        *out=n-count;
    return LIE_OK;
}
