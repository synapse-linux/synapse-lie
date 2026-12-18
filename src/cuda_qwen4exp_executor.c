/* SPDX-License-Identifier: MIT */
/* Existing C17 core executor binding. Transport and scheduling stay in lie_core. */
#define _POSIX_C_SOURCE 200809L
#include "lie/cuda_qwen4exp_executor.h"
#include "lie/cuda_qwen4exp_admission.h"
#include "lie/qwen_gguf_tokenizer.h"
#include "lie/qwen_chat.h"
#include "lie/cuda_qwen_checkpoint.h"
#include "cuda_qwen4exp_slot_checkpoint.h"
#include "cuda_qwen4exp_q4_policy.h"
#include "lie/state.h"
#include "lie/store.h"
#include "lie/cuda_qwen4exp_linear.h"
#include "lie/cuda_q8_0_mm.h"
#include "lie/generation_grammar.h"
#include "cuda_qsa_prefill_variants.h"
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
typedef struct {size_t used,limit;} grammar_heap;
typedef union {max_align_t alignment;size_t bytes;} grammar_allocation;
static void *grammar_allocate(void *ctx,size_t n) {
    grammar_heap *h=ctx;
    if(n>SIZE_MAX-sizeof(grammar_allocation)||n+sizeof(grammar_allocation)>h->limit-h->used)return NULL;
    grammar_allocation *p=malloc(n+sizeof(*p));if(!p)return NULL;
    p->bytes=n+sizeof(*p);h->used+=p->bytes;return p+1;
}
static void grammar_release(void *ctx,void *data) {
    if(!data)return;
    grammar_heap *h=ctx;grammar_allocation *p=(grammar_allocation *)data-1;h->used-=p->bytes;free(p);
}
struct lie_model {
    pthread_t owner;
    lie_gguf_file *file;
    lie_qwen4exp_gguf *model;
    lie_qwen_gguf_tokenizer *tokenizer;
    lie_cuda_qwen4exp_admission plan;
    lie_cuda_qwen4exp_resources *resources;
    lie_cuda_qwen4exp_resources_view view;
    struct lie_sequence *sequences[8];
    lie_cuda_qwen4exp_runtime *shared_runtime;
    grammar_heap grammar_host;
    lie_grammar_vocabulary *grammar_vocabulary;
    int32_t *grammar_bits;
    uint64_t state_domain;
    uint32_t width,closing,failed;
};
struct lie_sequence {
    lie_model *model;
    lie_cuda_qwen4exp_runtime *runtime;
    int32_t *prefix;
    float *cached_logits;
    size_t count;
    uint32_t slot,prefill_chunk;
    unsigned char cache_scope[32];
    lie_generation_options generation;
    lie_generation_grammar *grammar;
    atomic_bool cancelled;
    uint32_t started,ready,emitted,stopped;
    lie_eos_policy eos;
    int32_t last,terminal,forced,cached_token;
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
        /* Cohort gathers use the same direct I/O queue exposed by io_fd.
         * Wait on its completion notice as for serial PLE; GPU progression
         * retains the separate bounded polling path. */
        if(state.phase==LIE_QWEN4EXP_RUNTIME_PLE_ADMISSION||state.phase==LIE_QWEN4EXP_RUNTIME_PLE_IO||
           state.phase==LIE_QWEN4EXP_RUNTIME_COHORT_PLE_ADMISSION||
           state.phase==LIE_QWEN4EXP_RUNTIME_COHORT_PLE_IO) {
            struct pollfd fds[2]={{lie_cuda_qwen4exp_runtime_io_fd(q->runtime,0),POLLIN,0},
                {lie_cuda_qwen4exp_runtime_io_fd(q->runtime,1),POLLIN,0}};
            if(poll(fds,2,50)<0&&errno!=EINTR)return checked(q->model,fail(e,LIE_BACKEND_FAILED,"CUDA inference I/O wait failed"));
        } else {struct timespec delay={0,200000};nanosleep(&delay,NULL);}
    }
}
const char *lie_backend_name(void){return "qwen4exp-cuda";}
const char *lie_backend_ownership(void){return "lie-owned-c17-cuda";}
const char *lie_backend_dense_sampling(void){return "lie-cuda-bf16";}
uint32_t lie_model_tool_syntax_supported(lie_model *m){return m!=NULL;}
const char *lie_backend_source_pin(void){return "ds4:31a4f814eb0c1c653d5ca1a3ca9e68ffa6aac29e";}
lie_status lie_backend_open_batch(const char *path,const lie_model_options *o,uint32_t width,lie_model **out,lie_error *e) {
    if(!path||!o||!out||*out||o->abi_version!=LIE_EXECUTOR_ABI||o->struct_bytes!=sizeof(*o))
        return fail(e,LIE_INVALID,"Invalid CUDA executor admission");
    if(!width||width>8||o->rope_profile!=LIE_ROPE_NATIVE)
        return fail(e,LIE_UNSUPPORTED,"CUDA executor supports one to eight native-RoPE sequences");
    lie_model *m=calloc(1,sizeof(*m));if(!m)return LIE_RESOURCE_LIMIT;
    m->state_domain=atomic_fetch_add(&next_state_domain,1);
    if(!m->state_domain){free(m);return fail(e,LIE_RESOURCE_LIMIT,"CUDA state domain exhausted");}
    m->owner=pthread_self();m->width=width;*out=m;
    lie_status s=lie_gguf_open(path,&m->file,e);
    if(s==LIE_OK)s=lie_qwen4exp_gguf_open(m->file,&m->model,e);
    if(s!=LIE_OK){m->failed=1;return s;}
    const lie_qwen4exp_config *cfg=lie_qwen4exp_gguf_config(m->model);
    const uint64_t cells=cfg->vocabulary;
    lie_cuda_qwen4exp_admission_options a=lie_cuda_qwen4exp_policy_defaults();
    a.context=o->context_tokens;a.chunk=o->prefill_chunk_tokens;a.sessions=width;
    a.sampler_device_budget=32u*MIB+cells*192u;
    a.sampler_pinned_budget=8u*MIB+cells*48u;
    a.sampler_metadata_budget=8u*MIB+cells*16u;
    a.client_host_bytes=256u*MIB+(uint64_t)width*o->context_tokens*sizeof(int32_t)+
        (width>1?(uint64_t)width*cells*sizeof(float):0u);
    /* Shared vocabulary/transient construction plus bounded request grammars
     * and packed masks are part of admission before original weights load. */
    a.client_host_bytes+=128u*MIB+(uint64_t)width*64u*MIB;
    m->grammar_host.limit=128u*MIB;
    s=lie_cuda_qwen4exp_admit(m->model,&a,getenv("TENSORFOLD_MEMORY_RESERVE_GIB"),&m->plan,e);
    if(s==LIE_OK)s=lie_qwen_gguf_tokenizer_create(m->file,256u*MIB,&m->tokenizer,e);
    if(s==LIE_OK)s=lie_cuda_qwen4exp_resources_create_admitted(m->model,&m->plan,&m->resources,e);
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
        .native_batch_capacity=m->width,.weights_bytes=m->plan.weights.resident_bytes,
        .session_bytes=m->plan.state.device_bytes,.deferred_workspace_bytes=m->plan.resolved.workspace_budget};
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_model_policy_snapshot(lie_model *m,
    lie_cuda_qwen4exp_admission_options *out,lie_cuda_qwen4exp_weights_sizes *weights,
    lie_error *e) {
    lie_status s=owner(m,e);if(s!=LIE_OK)return s;
    if(!out||!weights)return fail(e,LIE_INVALID,"Missing CUDA policy snapshot destination");
    *out=m->plan.resolved;*weights=m->plan.weights;
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_model_profile_snapshot(lie_model *m,
    lie_cuda_qwen4exp_execution_profile *out,lie_error *e) {
    lie_status s=owner(m,e);if(s!=LIE_OK)return s;
    if(!out||!m->view.weights)return fail(e,LIE_INVALID,"Missing CUDA profile owner or destination");
    lie_cuda_qwen4exp_execution_profile p={0};
    s=lie_cuda_qwen4exp_weights_profile_snapshot(m->view.weights,&p.dispatch,e);
    if(s==LIE_OK)s=lie_cuda_qwen4exp_weights_snapshot(m->view.weights,&p.weights,e);
    lie_cuda_qwen4exp_runtime *runtime=m->shared_runtime;
    if(!runtime&&m->width==1u&&m->sequences[0])runtime=m->sequences[0]->runtime;
    if(s==LIE_OK&&runtime) {
        lie_cuda_qwen4exp_runtime_status state;
        s=lie_cuda_qwen4exp_runtime_snapshot(runtime,&state,e);
        if(s==LIE_OK){p.graphs=state.graphs;p.live_runtime=1u;}
    }
    if(s==LIE_OK)*out=p;
    return s;
}

lie_status lie_model_close(lie_model **p,lie_error *e) {
    if(!p||!*p)return LIE_INVALID;
    lie_model *m=*p;lie_status s=owner(m,e);if(s!=LIE_OK)return s;
    for(uint32_t i=0;i<m->width;++i)if(m->sequences[i])
        return fail(e,LIE_INVALID,"Close active sequences before their model");
    m->closing=1;const uint64_t deadline=now_ms()+60000u;
    while(m->resources) {
        s=lie_cuda_qwen4exp_resources_retire_step(&m->resources,e);if(s!=LIE_OK)return s;
        if(!m->resources)break;
        if(now_ms()>=deadline)return fail(e,LIE_BACKEND_FAILED,"CUDA model retirement timeout");
        struct pollfd fd={lie_cuda_qwen4exp_resources_fd(m->resources),POLLIN,0};
        if(poll(&fd,1,50)<0&&errno!=EINTR)return LIE_BACKEND_FAILED;
    }
    lie_vocabulary_release(m->grammar_vocabulary);grammar_release(&m->grammar_host,m->grammar_bits);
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
    uint32_t slot=0;while(slot<m->width&&m->sequences[slot])++slot;
    if(slot==m->width)return fail(e,LIE_RESOURCE_LIMIT,"CUDA executor sequence capacity is occupied");
    lie_sequence *q=calloc(1,sizeof(*q));if(!q)return LIE_RESOURCE_LIMIT;
    q->prefix=calloc(m->plan.resolved.context,sizeof(*q->prefix));
    if(m->width>1)q->cached_logits=malloc((size_t)lie_qwen4exp_gguf_config(m->model)->vocabulary*sizeof(float));
    if(!q->prefix||(m->width>1&&!q->cached_logits)){
        free(q->cached_logits);free(q->prefix);free(q);return LIE_RESOURCE_LIMIT;
    }
    q->model=m;q->slot=slot;q->terminal=q->forced=q->cached_token=-1;atomic_init(&q->cancelled,0);
    q->prefill_chunk=m->plan.resolved.chunk;
    q->generation=(lie_generation_options){.abi_version=LIE_GENERATION_ABI,.struct_bytes=sizeof(q->generation),.top_p=1,.seed=0};
    m->sequences[slot]=q;*out=q;return LIE_OK;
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
    if(q->model->width>1&&o->temperature>0)
        return fail(e,LIE_UNSUPPORTED,"CUDA cohort sampling currently supports greedy generation");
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
    if(q->started||(p!=LIE_EOS_STOP&&p!=LIE_EOS_IGNORE)||(q->grammar&&p!=LIE_EOS_STOP))return LIE_INVALID;
    q->eos=p;return LIE_OK;
}
static lie_status grammar_vocabulary(lie_model *m,lie_error *e) {
    if(m->grammar_vocabulary)return LIE_OK;
    const uint32_t count=lie_qwen4exp_gguf_config(m->model)->vocabulary;
    lie_token_piece *pieces=grammar_allocate(&m->grammar_host,(size_t)count*sizeof(*pieces));
    if(!pieces)return LIE_RESOURCE_LIMIT;
    memset(pieces,0,(size_t)count*sizeof(*pieces));
    size_t total=0;lie_status rc=LIE_OK;
    for(uint32_t i=0;i<count;++i) {
        size_t n=0;uint32_t control,stop;
        rc=lie_qwen_gguf_tokenizer_flags(m->tokenizer,(int32_t)i,&control,&stop,e);if(rc!=LIE_OK)break;
        rc=lie_qwen_gguf_tokenizer_piece(m->tokenizer,(int32_t)i,NULL,0,&n,e);
        if(rc!=LIE_OK&&rc!=LIE_BUFFER_SMALL)break;
        if(n>4096u||total>64u*MIB-n){rc=LIE_RESOURCE_LIMIT;break;}
        pieces[i].length=n;pieces[i].stop=stop!=0;total+=n;
    }
    unsigned char *bytes=NULL;
    if(rc==LIE_OK||rc==LIE_BUFFER_SMALL) {
        bytes=grammar_allocate(&m->grammar_host,total?total:1);
        if(!bytes)rc=LIE_RESOURCE_LIMIT;
        else {
            size_t at=0;
            for(uint32_t i=0;i<count;++i) {
                size_t n=pieces[i].length,got=0;
                rc=lie_qwen_gguf_tokenizer_piece(m->tokenizer,(int32_t)i,(char *)bytes+at,n,&got,e);
                if(rc!=LIE_OK||got!=n)break;
                pieces[i].bytes=bytes+at;at+=n;
            }
        }
    }
    if(rc==LIE_OK) {
        lie_vocabulary_description d;lie_vocabulary_description_init(&d);
        d.pieces=pieces;d.count=count;d.allocator=(lie_grammar_allocator){&m->grammar_host,grammar_allocate,grammar_release};
        if(lie_vocabulary_create(&d,&m->grammar_vocabulary)!=LIE_GRAMMAR_OK)
            rc=fail(e,LIE_RESOURCE_LIMIT,"Original vocabulary grammar trie exceeds its host reservation");
    }
    grammar_release(&m->grammar_host,bytes);grammar_release(&m->grammar_host,pieces);
    if(rc==LIE_OK) {
        size_t words=((size_t)count+31)/32;
        m->grammar_bits=grammar_allocate(&m->grammar_host,words*m->width*sizeof(int32_t));
        if(!m->grammar_bits){lie_vocabulary_release(m->grammar_vocabulary);m->grammar_vocabulary=NULL;rc=LIE_RESOURCE_LIMIT;}
    }
    return rc;
}
lie_status lie_sequence_constrain(lie_sequence *q,const lie_generation_constraints *o,lie_error *e) {
    lie_status s=q?usable(q->model,e):LIE_INVALID;if(s!=LIE_OK)return s;
    if(!o||q->started||q->grammar||q->eos!=LIE_EOS_STOP)
        return fail(e,LIE_INVALID,"Generation constraints require an unused stop-at-EOS sequence");
    lie_generation_grammar *g=NULL;
    s=lie_generation_grammar_create(o,lie_qwen_tool_syntax(),lie_qwen_reasoning_format()->close_marker,
        64u*MIB,&g,e);
    if(s==LIE_OK)s=grammar_vocabulary(q->model,e);
    if(s!=LIE_OK){lie_generation_grammar_close(&g);return s;}
    q->grammar=g;return LIE_OK;
}
static lie_status grammar_mask(lie_sequence *const *rows,size_t n,lie_error *e) {
    lie_model *m=rows[0]->model;uint32_t used=0,indices[8];
    const uint32_t vocab=lie_qwen4exp_gguf_config(m->model)->vocabulary,words=(vocab+31u)/32u;
    for(size_t i=0;i<n;++i)if(rows[i]->grammar) {
        const uint8_t *mask=NULL;size_t count=0;
        lie_status s=lie_generation_grammar_mask(rows[i]->grammar,m->grammar_vocabulary,&mask,&count,e);
        if(s!=LIE_OK)return s;
        if(count!=vocab)return fail(e,LIE_INVALID,"Grammar vocabulary differs from original logits width");
        uint32_t *bits=(uint32_t *)m->grammar_bits+(size_t)used*words;memset(bits,0,(size_t)words*4u);
        for(uint32_t k=0;k<vocab;++k)if(mask[k])bits[k/32u]|=UINT32_C(1)<<(k%32u);
        indices[used++]=(uint32_t)i;
    }
    if(!used)return LIE_OK;
    lie_grammar_constraint_window w={.rows=(uint32_t)n,.constrained_rows=used,.words=words,
        .indices=indices,.bits=m->grammar_bits,.generation=1};
    return lie_cuda_qwen4exp_runtime_sampling_mask(rows[0]->runtime,&w,e);
}
static lie_status sample_ready(lie_sequence *q,int32_t *token,lie_error *e) {
    lie_sequence *rows[]={q};lie_status s=grammar_mask(rows,1,e);
    if(s==LIE_OK)s=lie_cuda_qwen4exp_runtime_sampling_begin(q->runtime,e);
    const uint64_t deadline=now_ms()+60000u;
    while(s==LIE_OK) {
        uint32_t ready=0;s=lie_cuda_qwen4exp_runtime_sampling_advance(q->runtime,&ready,token,e);
        if(s!=LIE_OK||ready)break;
        if(now_ms()>=deadline)return fail(e,LIE_BACKEND_FAILED,"CUDA constrained sampling timeout");
        struct pollfd fds[2]={{lie_cuda_qwen4exp_runtime_sampling_fd(q->runtime,0),POLLIN,0},
            {lie_cuda_qwen4exp_runtime_sampling_fd(q->runtime,1),POLLIN,0}};
        if(poll(fds,2,50)<0&&errno!=EINTR)return fail(e,LIE_BACKEND_FAILED,"CUDA constrained sampling wait failed");
    }
    return s;
}
static lie_status start(lie_sequence *q,lie_error *e) {
    lie_model *m=q->model;
    if(m->width>1) {
        if(!m->shared_runtime) {
            lie_status s=lie_cuda_qwen4exp_runtime_create(m->model,m->view.weights,
                m->view.table,m->view.io,m->view.memory,&m->plan.runtime,
                &m->shared_runtime,e);
            if(s!=LIE_OK){m->failed=1;return s;}
            lie_draft_sampling profiles[8]={0};
            lie_cuda_qwen4exp_sampling_slots_options o={
                .abi_version=LIE_CUDA_QWEN4EXP_SAMPLING_SLOTS_ABI,
                .struct_bytes=sizeof(o),.profile_count=m->width,.profiles=profiles,
                .device_budget_bytes=m->plan.resolved.sampler_device_budget,
                .pinned_budget_bytes=m->plan.resolved.sampler_pinned_budget,
                .metadata_budget_bytes=m->plan.resolved.sampler_metadata_budget};
            s=lie_cuda_qwen4exp_runtime_sampling_configure_slots(m->shared_runtime,&o,e);
            if(s!=LIE_OK){m->failed=1;return s;}
        }
        q->runtime=m->shared_runtime;q->started=1;return LIE_OK;
    }
    lie_status s=lie_cuda_qwen4exp_runtime_create(m->model,m->view.weights,m->view.table,m->view.io,
        m->view.memory,&m->plan.runtime,&q->runtime,e);
    q->started=1;
    if(s!=LIE_OK){m->failed=1;return s;}
    if(q->generation.temperature>0||q->grammar) {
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
static lie_status cache_cohort_frontier(lie_sequence *q,lie_error *e) {
    const size_t count=lie_qwen4exp_gguf_config(q->model->model)->vocabulary;
    lie_status s=lie_cuda_qwen4exp_runtime_checkpoint_logits_read(q->runtime,
        q->cached_logits,count,e);
    int32_t selected=-1;
    if(s==LIE_OK)s=q->grammar?sample_ready(q,&selected,e):lie_cuda_qwen4exp_runtime_argmax(q->runtime,&selected,e);
    if(s!=LIE_OK)return checked(q->model,s);
    q->cached_token=selected;q->ready=1;return LIE_OK;
}
static lie_status commit_token(lie_sequence *q,int32_t token,
                               lie_decode_result *out,lie_error *e) {
    if(atomic_load(&q->cancelled))return LIE_CANCELLED;
    uint32_t stop=0;
    lie_status s=lie_model_token_is_stop(q->model,token,&stop,e);if(s!=LIE_OK)return s;
    if(q->grammar) {
        s=lie_generation_grammar_accept(q->grammar,q->model->grammar_vocabulary,(uint32_t)token,e);
        if(s!=LIE_OK)return s;
    }
    if(stop&&q->eos==LIE_EOS_STOP){
        q->stopped=1;q->terminal=token;
        *out=(lie_decode_result){.token=token,.stop=1,.position=(uint32_t)q->count};
    } else {
        q->last=token;q->prefix[q->count++]=token;q->emitted++;
        *out=(lie_decode_result){.token=token,.emitted=1,.position=(uint32_t)q->count};
    }
    q->ready=0;q->forced=q->cached_token=-1;return LIE_OK;
}
lie_status lie_sequence_prefill(lie_sequence *q,const int32_t *tokens,size_t n,lie_error *e) {
    lie_status s=q?usable(q->model,e):LIE_INVALID;if(s!=LIE_OK)return s;
    if(atomic_load(&q->cancelled))return LIE_CANCELLED;
    if(!tokens||q->emitted||n<=q->count||n>q->model->plan.resolved.context||n-q->count>q->model->plan.resolved.chunk||
       (q->count&&memcmp(tokens,q->prefix,q->count*sizeof(*tokens))))return LIE_INVALID;
    const uint32_t vocab=lie_qwen4exp_gguf_config(q->model->model)->vocabulary;
    for(size_t i=q->count;i<n;++i)if(tokens[i]<0||(uint32_t)tokens[i]>=vocab)return LIE_INVALID;
    if(!q->started)s=start(q,e);
    if(s==LIE_OK&&q->ready){
        if(q->model->width==1)s=lie_cuda_qwen4exp_runtime_logits_discard(q->runtime,e);
        if(s==LIE_OK)q->ready=0;
    }
    if(s==LIE_OK)s=lie_cuda_qwen4exp_runtime_begin_slot_window(q->runtime,q->slot,
        tokens+q->count,(uint32_t)(n-q->count),LIE_CUDA_QMM_PREFILL,1,e);
    if(s==LIE_OK)s=drive(q,e);
    if(s==LIE_OK&&q->model->width>1)s=cache_cohort_frontier(q,e);
    if(s!=LIE_OK)return checked(q->model,s);
    memcpy(q->prefix,tokens,n*sizeof(*tokens));q->count=n;
    return atomic_load(&q->cancelled)?LIE_CANCELLED:LIE_OK;
}
lie_status lie_sequence_decode(lie_sequence *q,lie_decode_result *out,lie_error *e) {
    lie_status s=q?usable(q->model,e):LIE_INVALID;if(s!=LIE_OK)return s;
    if(!out||!q->count||q->stopped||q->count>=q->model->plan.resolved.context)return LIE_INVALID;
    if(atomic_load(&q->cancelled))return LIE_CANCELLED;
    if(q->model->width>1) {
        if(!q->ready){
            s=lie_cuda_qwen4exp_runtime_begin_slot_window(q->runtime,q->slot,
                &q->last,1,LIE_CUDA_QMM_DECODE,1,e);
            if(s==LIE_OK)s=drive(q,e);
            if(s==LIE_OK)s=cache_cohort_frontier(q,e);
            if(s!=LIE_OK)return checked(q->model,s);
        }
        return commit_token(q,q->forced>=0?q->forced:q->cached_token,out,e);
    }
    if(!q->ready) {
        s=lie_cuda_qwen4exp_runtime_begin_slot_window(q->runtime,q->slot,&q->last,1,LIE_CUDA_QMM_DECODE,1,e);
        if(s==LIE_OK)s=drive(q,e);
        if(s!=LIE_OK)return checked(q->model,s);
    }
    int32_t token=-1;
    if(q->forced>=0){token=q->forced;s=lie_cuda_qwen4exp_runtime_logits_discard(q->runtime,e);}
    else if(q->generation.temperature==0&&!q->grammar)s=lie_cuda_qwen4exp_runtime_argmax(q->runtime,&token,e);
    else s=sample_ready(q,&token,e);
    if(s!=LIE_OK)return checked(q->model,s);
    return commit_token(q,token,out,e);
}
lie_status lie_sequences_decode(lie_sequence *const *rows,size_t n,lie_decode_outcome *out,lie_error *e) {
    if(!rows||!out||!n||n>8||!rows[0])return LIE_INVALID;
    if(n==1){
        lie_decode_outcome result={0};result.status=lie_sequence_decode(rows[0],&result.result,e);
        if(result.status!=LIE_OK&&result.status!=LIE_CANCELLED)return result.status;
        *out=result;return LIE_OK;
    }
    lie_model *m=rows[0]->model;
    lie_status s=usable(m,e);if(s!=LIE_OK)return s;
    if(m->width<n||!m->shared_runtime)return LIE_INVALID;
    uint32_t seen=0,pending_count=0,pending[8]={0};
    lie_decode_outcome result[8]={0};
    int32_t tokens[8]={0};
    for(size_t i=0;i<n;++i) {
        lie_sequence *q=rows[i];
        if(!q||q->model!=m||q->slot>=m->width||
           (seen&(1u<<q->slot))||q->runtime!=m->shared_runtime||!q->count||q->stopped||
           q->count>=m->plan.resolved.context)return LIE_INVALID;
        seen|=1u<<q->slot;
    }
    for(size_t i=0;i<n;++i) {
        lie_sequence *q=rows[i];
        if(atomic_load(&q->cancelled))result[i].status=LIE_CANCELLED;
        else if(q->ready)tokens[i]=q->cached_token;
        else pending[pending_count++]=(uint32_t)i;
    }
    if(pending_count==1u) {
        const uint32_t i=pending[0];
        result[i].status=lie_sequence_decode(rows[i],&result[i].result,e);
        if(result[i].status!=LIE_OK&&result[i].status!=LIE_CANCELLED)return result[i].status;
    } else if(pending_count>1u) {
        lie_cuda_qwen4exp_runtime_cohort_item items[8];
        for(uint32_t i=0;i<pending_count;++i)items[i]=(lie_cuda_qwen4exp_runtime_cohort_item){
            .slot=rows[pending[i]]->slot,.physical_token_id=rows[pending[i]]->last};
        s=lie_cuda_qwen4exp_runtime_begin_decode_cohort(m->shared_runtime,items,pending_count,e);
        lie_sequence *first=rows[pending[0]];
        if(s==LIE_OK)s=drive(first,e);
        first->ready=0;
        lie_sequence *mask_rows[8];for(uint32_t i=0;i<pending_count;++i)mask_rows[i]=rows[pending[i]];
        if(s==LIE_OK)s=grammar_mask(mask_rows,pending_count,e);
        if(s==LIE_OK)s=lie_cuda_qwen4exp_runtime_cohort_sampling_begin(m->shared_runtime,e);
        uint32_t slots[8]={0},count=0,ready=0;
        int32_t selected[8]={0};
        const uint64_t deadline=now_ms()+60000u;
        while(s==LIE_OK&&!ready){
            s=lie_cuda_qwen4exp_runtime_cohort_sampling_advance(m->shared_runtime,
                &ready,slots,8,selected,8,&count,e);
            if(s!=LIE_OK||ready)break;
            if(now_ms()>=deadline){s=fail(e,LIE_BACKEND_FAILED,"CUDA cohort sampling timeout");break;}
            struct pollfd fds[2]={{lie_cuda_qwen4exp_runtime_sampling_fd(m->shared_runtime,0),POLLIN,0},
                {lie_cuda_qwen4exp_runtime_sampling_fd(m->shared_runtime,1),POLLIN,0}};
            if(poll(fds,2,50)<0&&errno!=EINTR){
                s=fail(e,LIE_BACKEND_FAILED,"CUDA cohort sampling wait failed");break;
            }
        }
        if(s!=LIE_OK) {
            /* The runtime can report the original descriptor error after
             * retiring the window and entering its terminal failed phase. */
            lie_cuda_qwen4exp_runtime_status state;
            if(s!=LIE_BACKEND_FAILED&&
               lie_cuda_qwen4exp_runtime_snapshot(m->shared_runtime,&state,NULL)==LIE_OK&&
               state.phase==LIE_QWEN4EXP_RUNTIME_FAILED)
                s=LIE_BACKEND_FAILED;
            return checked(m,s);
        }
        if(count!=pending_count)return checked(m,fail(e,LIE_BACKEND_FAILED,"CUDA cohort returned an unexpected row count"));
        for(uint32_t i=0;i<count;++i){
            if(slots[i]!=rows[pending[i]]->slot)
                return checked(m,fail(e,LIE_BACKEND_FAILED,"CUDA cohort changed request slot order"));
            tokens[pending[i]]=selected[i];
        }
    }
    /* Ready rows keep their own frontier while peers advance. Cancellation is
     * a row outcome; it must never cancel an unrelated member of the cohort. */
    for(size_t i=0;i<n;++i){
        if(result[i].status==LIE_CANCELLED||(pending_count==1u&&pending[0]==i))continue;
        result[i].status=commit_token(rows[i],rows[i]->forced>=0?rows[i]->forced:tokens[i],
            &result[i].result,e);
        if(result[i].status!=LIE_OK&&result[i].status!=LIE_CANCELLED)return result[i].status;
    }
    memcpy(out,result,n*sizeof(*out));return LIE_OK;
}

lie_status lie_sequence_resume_after_terminal(lie_sequence *s, uint32_t position, lie_error *e) {
    (void)s; (void)position; (void)e;
    return LIE_UNSUPPORTED;
}
lie_status lie_sequence_force_next_token(lie_sequence *q,int32_t t,lie_error *e) {
    lie_status s=q?usable(q->model,e):LIE_INVALID;if(s!=LIE_OK)return s;
    if(!q->count||q->stopped||t<0||(uint32_t)t>=lie_qwen4exp_gguf_config(q->model->model)->vocabulary)return LIE_INVALID;
    if(q->grammar) {
        const uint8_t *mask=NULL;size_t count=0;
        s=lie_generation_grammar_mask(q->grammar,q->model->grammar_vocabulary,&mask,&count,e);
        if(s!=LIE_OK)return s;
        if((size_t)t>=count||!mask[t])return fail(e,LIE_INVALID,"Forced token violates generation grammar");
    }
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
    if(q->model->width>1) {
        if(!q->ready) {
            if(q->count>=q->model->plan.resolved.context)
                return fail(e,LIE_RESOURCE_LIMIT,"CUDA sequence has reached its context limit");
            s=lie_cuda_qwen4exp_runtime_begin_slot_window(q->runtime,q->slot,
                &q->last,1,LIE_CUDA_QMM_DECODE,1,e);
            if(s==LIE_OK)s=drive(q,e);
            if(s==LIE_OK)s=cache_cohort_frontier(q,e);
            if(s!=LIE_OK)return checked(q->model,s);
        }
        memcpy(out,q->cached_logits,count*sizeof(*out));return LIE_OK;
    }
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
    lie_model *m=q->model;
    if(m->width>1) {
        uint32_t others=0;
        for(uint32_t i=0;i<m->width;++i)if(i!=q->slot&&m->sequences[i])++others;
        if(others&&m->shared_runtime&&!m->failed&&q->started){
            s=lie_cuda_qwen4exp_runtime_slot_recycle(m->shared_runtime,q->slot,e);
            if(s!=LIE_OK)return s;
        }
        if(!others&&m->shared_runtime){
            const uint64_t deadline=now_ms()+60000u;
            while(m->shared_runtime){
                s=lie_cuda_qwen4exp_runtime_io_drain(m->shared_runtime,e);
                if(s!=LIE_OK)return s;
                s=lie_cuda_qwen4exp_runtime_close(&m->shared_runtime,e);
                if(s==LIE_OK)break;
                if(s!=LIE_INVALID||now_ms()>=deadline)return s;
                struct pollfd fds[2]={{lie_cuda_qwen4exp_runtime_io_fd(m->shared_runtime,0),POLLIN,0},
                    {lie_cuda_qwen4exp_runtime_io_fd(m->shared_runtime,1),POLLIN,0}};
                if(poll(fds,2,50)<0&&errno!=EINTR)return LIE_BACKEND_FAILED;
            }
        }
        lie_generation_grammar_close(&q->grammar);
        m->sequences[q->slot]=NULL;free(q->cached_logits);free(q->prefix);free(q);
        *ptr=NULL;return LIE_OK;
    }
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
    lie_generation_grammar_close(&q->grammar);
    m->sequences[q->slot]=NULL;free(q->prefix);free(q);*ptr=NULL;return LIE_OK;
}

int lie_backend_prefix_state_supported(void) { return 1; }
const char *lie_backend_state_format(void) { return "qwen4exp-cuda-aligned-v2"; }

static int slot_checkpoint_supported(const lie_model *m) {
    const lie_qwen4exp_config *cfg=lie_qwen4exp_gguf_config(m->model);
    if(m->plan.resolved.kv_bits!=8u||m->plan.runtime.output_f32)return 0;
    /* The GGUF loader validates both layouts. The routed down padding
     * differs, but neither routed weights nor scratch enter State. */
    if(cfg->expert_width!=640u||cfg->down_logical_width!=cfg->expert_width)return 0;
    if(cfg->down_physical_width==768u)return 1;
    return cfg->down_physical_width==cfg->expert_width&&
           !m->plan.resolved.fp8_prefill_budget&&!lie_qwen4exp_q4_down_mma();
}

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
    char policy[576];
    const char *qsa_refine_policy="";
#if LIE_SPARK_QSA_REFINE_PREFILL
    if(lie_cuda_qsa_refine_geometry(m->plan.resolved.sessions,m->plan.resolved.kv_bits,
           m->plan.runtime.qsa_tile_rows,m->plan.resolved.context)&&
       prop.major==12&&prop.minor==1&&prop.multiProcessorCount==48) {
        const lie_qwen4exp_config *cfg=lie_qwen4exp_gguf_config(m->model);
        if(cfg->down_physical_width!=cfg->expert_width)
            qsa_refine_policy="/qsa-refine-deep=1";
    }
#endif
    uint32_t qsa_native=0u;
#if LIE_SPARK_QSA_NATIVE_SCORE || LIE_SPARK_QSA_NATIVE_SELECT
    const lie_qwen4exp_config *qsa_cfg=lie_qwen4exp_gguf_config(m->model);
    if(qsa_cfg->down_physical_width!=qsa_cfg->expert_width)
        qsa_native=lie_cuda_qsa_native_prefill_variants(prop.major,prop.minor,
            prop.multiProcessorCount,m->plan.resolved.sessions,m->plan.resolved.kv_bits,
            m->plan.runtime.qsa_tile_rows,m->plan.resolved.context);
#endif
    const char *shared_down_policy="";
#if LIE_SPARK_Q8_SHARED_DOWN_PREFILL
    const lie_qwen4exp_config *cfg=lie_qwen4exp_gguf_config(m->model);
    if(cfg->down_physical_width!=cfg->expert_width&&m->plan.resolved.packed_dense_decode&&
       m->plan.resolved.chunk>=2048u&&!(m->plan.runtime.shared_expert_fusion&1u))
        shared_down_policy="/shared-down=1";
#endif
    /* The prefill arithmetic is part of a persistent prefix's identity.
     * Keep checkpoints from different shared/packed/FP8 policies separate. */
    int n=snprintf(policy,sizeof(policy),
        "lie-qwen4exp-cuda-aligned-v3/prefill-only/kv8/ctx=%u/chunk=%u/"
        "gpu=%s/cc=%d.%d/runtime=%d/driver=%d/"
        "gdn=%u/qsa=%u/packed-expert=%u/dense=%u/"
        "shared=%u/packed-gu=%u/packed-down=%u/fp8-budget=%llu/"
        "ds4-blas=%u/gdn-pp=%u/gdn-tg=%u/hc-write=%u/shared-vector=%u/q8-paired-stage=%u/hc-q8=%u%s%s%s%s%s%s",
        m->plan.resolved.context,m->plan.resolved.chunk,uuid,
        prop.major,prop.minor,runtime,driver,
        m->plan.runtime.gdn_projection_fusion,
        m->plan.runtime.qsa_projection_fusion,
        m->plan.runtime.packed_expert_decode,
        m->plan.resolved.packed_dense_decode,
        m->plan.runtime.shared_expert_fusion,
        m->plan.runtime.packed_gate_up_prefill,
        m->plan.runtime.packed_down_prefill,
        (unsigned long long)m->plan.resolved.fp8_prefill_budget,
        lie_cuda_qwen4exp_ds4_dense_prefill_enabled(),
        lie_cuda_gdn_ds4_prefill_enabled(),lie_cuda_gdn_ds4_decode_enabled(),
        lie_cuda_qwen4exp_hc_writeback_variant(),lie_cuda_qwen4exp_shared_q8_vector_enabled(),
        lie_cuda_q8_0_paired_stage_enabled(),lie_cuda_qwen4exp_hc_q8_variant(),
        m->plan.runtime.shared_pair_enabled?"/shared-pair=1":"",shared_down_policy,qsa_refine_policy,
        qsa_native&LIE_CUDA_QWEN4EXP_QSA_FULLWARP_SCORE?"/qsa-fullwarp=1":"",
        qsa_native&LIE_CUDA_QWEN4EXP_QSA_REGISTER_SELECT?"/qsa-register-select=1":"",
        m->plan.resolved.sessions>1u&&(qsa_native||*qsa_refine_policy)?"/qsa-multislot=1":"");
    if(n<0||(size_t)n>=sizeof(policy))return LIE_RESOURCE_LIMIT;
    if(m->width>1u&&slot_checkpoint_supported(m)) {
        size_t left=sizeof(policy)-(size_t)n;
        int added=snprintf(policy+n,left,"/slot-checkpoint=1/width=%u",m->width);
        if(added<0||(size_t)added>=left)return LIE_RESOURCE_LIMIT;
        const lie_qwen4exp_config *slot_cfg=lie_qwen4exp_gguf_config(m->model);
        if(slot_cfg->down_physical_width==slot_cfg->expert_width) {
            /* Full groups, grouped tails and the shared Q8 math selector.
             * Keep both the singleton and Q2 cohort identities unchanged. */
            n+=added;left-=(size_t)added;
            const int grouped=lie_qwen4exp_q4_grouped_prefill();
            const unsigned min_rows=grouped?lie_qwen4exp_q4_grouped_tail_min():0u;
            added=snprintf(policy+n,left,"/q4-pp=%d%d%d/tail-min=%u",grouped,
                min_rows!=0u,lie_qwen4exp_q4_shared_q8_prefill(grouped),min_rows);
            if(added<0||(size_t)added>=left)return LIE_RESOURCE_LIMIT;
        }
    }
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
    if(q->model->width>1u)l.model_data[2]=q->model->width;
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
    const lie_model *m=q->model;
    if(m->width>1u) {
        if(!slot_checkpoint_supported(m)||!q->cached_logits)
            return fail(e,LIE_UNSUPPORTED,"CUDA cohort checkpoints require a supported Q2 or Q4 profile, KV8 and BF16 logits");
        if(q->slot>=m->width||m->sequences[q->slot]!=q)return LIE_INVALID;
    }
    uint32_t count=0;
    if(source) {
        if(q->started||q->count||q->stopped||
           source->token_count>q->model->plan.resolved.context)
            return fail(e,LIE_INVALID,"CUDA checkpoint destination is not empty");
        count=source->token_count;
    } else {
        if(!q->runtime||!q->ready||q->emitted||!q->count)
            return fail(e,LIE_UNSUPPORTED,"CUDA checkpoint requires completed prompt prefill");
        if(m->width>1u) {
            if(q->runtime!=m->shared_runtime||q->cached_token<0)return LIE_INVALID;
            lie_cuda_qwen_state *state=NULL;
            s=lie_cuda_qwen4exp_runtime_checkpoint_slot(q->runtime,q->slot,
                (uint32_t)q->count,&state,e);
            if(s!=LIE_OK)return s;
        } else {
            lie_cuda_qwen4exp_runtime_status runtime={0};
            s=lie_cuda_qwen4exp_runtime_snapshot(q->runtime,&runtime,e);
            if(s!=LIE_OK)return s;
            if(runtime.phase!=LIE_QWEN4EXP_RUNTIME_READY||
               runtime.state.phase!=LIE_QWEN_STATE_IDLE||
               runtime.state.position!=q->count)
                return fail(e,LIE_UNSUPPORTED,"CUDA checkpoint frontier is not retired");
        }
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
    if(q->model->width>1u) {
        s=lie_cuda_qwen4exp_runtime_checkpoint_slot(q->runtime,q->slot,l->token_count,&state,e);
        if(s==LIE_OK)s=lie_cuda_qwen_checkpoint_read(state,l,payload,bytes,e);
        /* The shared device head may already contain another request. */
        if(s==LIE_OK)memcpy((char*)payload+logits->offset,q->cached_logits,logits->bytes);
        return checked(q->model,s);
    }
    s=lie_cuda_qwen4exp_runtime_checkpoint_state(q->runtime,&state,e);
    if(s==LIE_OK) {
        const lie_qwen4exp_layer *layer=lie_qwen4exp_gguf_layer(q->model->model,0u);
        if(layer->gate_experts.info->type==LIE_GGUF_IQ2_XXS)
            s=lie_cuda_qwen_checkpoint_read_q2_c1(state,l,payload,bytes,e);
        else
            s=lie_cuda_qwen_checkpoint_read(state,l,payload,bytes,e);
    }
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
    const float *head=(const float*)((const char*)payload+logits->offset);
    const int cohort=q->model->width>1u;
    /* Reject malformed heads before mutating any State in a shared runtime. */
    if(cohort)for(uint32_t i=0;i<vocab;++i) {
        uint32_t bits;memcpy(&bits,&head[i],sizeof(bits));
        if((bits&UINT32_C(0xffff))||!isfinite(head[i]))return LIE_INVALID;
    }
    s=start(q,e);
    lie_cuda_qwen_state *state=NULL;
    if(s==LIE_OK)s=cohort?
        lie_cuda_qwen4exp_runtime_checkpoint_slot(q->runtime,q->slot,0u,&state,e):
        lie_cuda_qwen4exp_runtime_checkpoint_state(q->runtime,&state,e);
    if(s==LIE_OK)s=lie_cuda_qwen_state_cache_ensure(state,l->token_count,e);
    if(s==LIE_OK)s=lie_cuda_qwen_checkpoint_write(state,l,payload,bytes,e);
    if(s==LIE_OK&&cohort) {
        s=lie_cuda_qwen4exp_runtime_checkpoint_slot_logits_write(q->runtime,q->slot,
            l->token_count,head,logits->shape[0],e);
        if(s==LIE_OK)s=cache_cohort_frontier(q,e);
    } else if(s==LIE_OK)
        s=lie_cuda_qwen4exp_runtime_checkpoint_logits_write(q->runtime,head,logits->shape[0],e);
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
