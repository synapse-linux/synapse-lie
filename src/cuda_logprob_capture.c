/* SPDX-License-Identifier: MIT */
/* TensorFold17c73e18 cuda.logprobs.capture, concrete shared C17 owner.
 * Numerical work is in separately attributed original CUDA components. */
#include "lie/cuda_logprob_capture.h"
#include "lie/cuda_logprob_keys.h"
#include "lie/cuda_logprob_rows.h"
#include "lie/cuda_topk_order.h"
#include "cuda_topk_internal.h"
#include "cuda_sort_internal.h"
#include <cuda_runtime_api.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
enum {SELECTED,ROW_IDS,TOKEN_IDS,PARTS,LSE,GATHER,CAST,SCORE,KVALUES,KIDS,KSCRATCH,KSCAN,
    SVALUES,SIDS,SSCRATCH,SPRIMARY,SSEGMENT,GATHERED,KEY0,ROLES=KEY0+LIE_LKEY_ROLES};
typedef struct {lie_cuda_topk_scan_plan scan;lie_cuda_sort_sdk_plan sort;} profile;
struct lie_cuda_logprob_capture {
    pthread_t owner;int device;
    lie_cuda_memory *memory;lie_cuda_completion *completion;void *stream;
    lie_cuda_logprob_lse *lse;const lie_cuda_logprob_lse_bundle *bundle;
    lie_cuda_logprob_capture_options options;lie_cuda_logprob_capture_sizes sizes;
    lie_cuda_logprob_capture_status state;lie_cuda_completion_ticket ticket;
    lie_cuda_topk_device hardware;profile *profiles;
    uint32_t pinned,needs_drain,selected,source_rows,k,max_grid_y;
    lie_cuda_span arena,host,logits,guard;
    uint64_t offsets[ROLES],bytes[ROLES],host_tokens,host_rows,host_chosen,host_scores,host_ids,host_guard;
    int32_t *tokens;uint64_t *positions;int64_t *rows;lie_probability_observation *observations;
    lie_probabilities *collector;
    uint64_t captures,chunks,frontiers;
};
static lie_status fail(lie_error *e,lie_status r,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return r;}
static lie_status result(cudaError_t r,lie_error *e) {return r==cudaSuccess?LIE_OK:fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(r));}
static lie_status owner(lie_cuda_logprob_capture *p,uint32_t failed,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing original logprob capture owner");
    if(!pthread_equal(p->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Original logprob capture belongs to another thread");
    int device;TRY(result(cudaGetDevice(&device),e));if(device!=p->device)return fail(e,LIE_WRONG_OWNER,"Original logprob capture belongs to another device");
    if(!failed && p->state.phase==LIE_LCAP_FAILED)return fail(e,LIE_BACKEND_FAILED,"Original logprob capture is poisoned");
    return LIE_OK;
}
static uint64_t aligned(uint64_t n) {return (n+255)&~UINT64_C(255);}
static void grow(uint64_t *n,uint64_t value) {if(*n<value)*n=value;}
static int overlap(const void *a,uint64_t n,const void *b,uint64_t m) {uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return n && m && (x<=y?y-x<n:x-y<m);}
static int external(lie_cuda_logprob_capture *p,const void *a,uint64_t n,uint32_t alignment) {
    uintptr_t at=(uintptr_t)a;
    return (!n || (at && !(at%alignment) && n<=SIZE_MAX && n<=UINTPTR_MAX-at)) &&
        !overlap(a,n,p,p->sizes.metadata_bytes-lie_cuda_logprob_lse_storage()) && !overlap(a,n,p->arena.data,p->arena.bytes) && !overlap(a,n,p->host.data,p->host.bytes);
}
static lie_cuda_span lane(lie_cuda_logprob_capture *p,uint32_t role,uint64_t n) {
    return n && n<=p->bytes[role] && p->arena.data?(lie_cuda_span){(char *)p->arena.data+p->offsets[role],n}:(lie_cuda_span){0};
}
static lie_cuda_span host(lie_cuda_logprob_capture *p,uint64_t at,uint64_t n) {
    return n && p->host.data && at<=p->host.bytes && n<=p->host.bytes-at?(lie_cuda_span){(char *)p->host.data+at,n}:(lie_cuda_span){0};
}
static uint32_t mode(const lie_cuda_logprob_capture *p) {return p->k>4096?LIE_CUDA_SORT_OUT_OF_PLACE:LIE_CUDA_SORT_INPLACE;}
static lie_status prepare(lie_cuda_logprob_capture *p,lie_error *e) {
    uint32_t maximum=p->sizes.maximum_batch,V=p->options.columns,k=p->k;
    for(uint32_t n=1;n<=maximum && k;++n) {
        lie_cuda_topk_sizes z;TRY(lie_cuda_topk_i64_plan(n,V,k,1,&p->hardware,&z,e));
        TRY(lie_cuda_topk_scan_prepare(&z,p->stream,&p->profiles[n-1].scan,e));
        TRY(lie_cuda_sort_i64_prepare(n,k,1,mode(p),p->stream,&p->profiles[n-1].sort,e));
        lie_cuda_sort_sizes sort;TRY(lie_cuda_sort_plan(n,k,8,1,mode(p),p->profiles[n-1].sort.minimum_grid,&sort,e));
        grow(p->bytes+KVALUES,z.values_bytes);grow(p->bytes+KIDS,z.indices_bytes);grow(p->bytes+KSCRATCH,z.scratch_bytes);
        grow(p->bytes+KSCAN,z.multiblock?(p->profiles[n-1].scan.bytes?p->profiles[n-1].scan.bytes:1):0);
        if(mode(p)) {
            grow(p->bytes+SVALUES,sort.values_bytes);grow(p->bytes+SIDS,sort.indices_bytes);grow(p->bytes+SSCRATCH,sort.scratch_bytes);
            grow(p->bytes+SPRIMARY,p->profiles[n-1].sort.primary_bytes?p->profiles[n-1].sort.primary_bytes:1);
            grow(p->bytes+SSEGMENT,sort.kind==LIE_CUDA_SORT_FULL_SEGMENTS?(p->profiles[n-1].sort.segment_bytes?p->profiles[n-1].sort.segment_bytes:1):0);
            grow(p->bytes+GATHERED,z.indices_bytes);
        }
    }
    uint64_t width=(uint64_t)maximum*(k?k:1);
    lie_cuda_logprob_lse_sizes lse;TRY(lie_cuda_logprob_lse_plan(p->bundle,maximum,&lse,e));
    p->bytes[SELECTED]=(uint64_t)maximum*V*2;p->bytes[ROW_IDS]=p->bytes[TOKEN_IDS]=(uint64_t)maximum*8;
    p->bytes[PARTS]=lse.parts_bytes;p->bytes[LSE]=lse.lse_bytes;
    p->bytes[GATHER]=width*2;p->bytes[CAST]=p->bytes[SCORE]=width*4;
    uint64_t total=0;for(uint32_t i=0;i<KEY0;++i){total=aligned(total);p->offsets[i]=total;total+=p->bytes[i];}
    if(k) {
        lie_cuda_logprob_keys_sizes keys;TRY(lie_cuda_logprob_keys_plan(maximum,V,&keys,e));
        uint32_t slots[LIE_LKEY_ROLES],last[LIE_LKEY_ROLES]={0},used=0;uint64_t extents[LIE_LKEY_ROLES]={0},starts[LIE_LKEY_ROLES];
        for(uint32_t i=0;i<LIE_LKEY_ROLES;++i) {
            uint32_t at=0;while(at<used && (last[at]>=keys.first[i] || extents[at]<keys.bytes[i]))++at;
            if(at==used){last[at]=keys.last[i];extents[at]=keys.bytes[i];++used;}
            else last[at]=keys.last[i];
            slots[i]=at;
            p->bytes[KEY0+i]=keys.bytes[i];
        }
        for(uint32_t i=0;i<used;++i){total=aligned(total);starts[i]=total;total+=extents[i];}
        for(uint32_t i=0;i<LIE_LKEY_ROLES;++i)p->offsets[KEY0+i]=starts[slots[i]];
    }
    p->sizes.device_bytes=total;
    uint64_t h=0;
    p->host_tokens=h;h=aligned(h+(uint64_t)maximum*8);p->host_rows=h;h=aligned(h+(uint64_t)maximum*8);
    p->host_chosen=h;h=aligned(h+(uint64_t)maximum*4);p->host_scores=h;h=aligned(h+(uint64_t)maximum*k*4);
    p->host_ids=h;h=aligned(h+(uint64_t)maximum*k*8);p->host_guard=h;p->sizes.pinned_bytes=h+4;
    if(total>p->options.device_budget_bytes || p->sizes.pinned_bytes>p->options.pinned_budget_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Original logprob capture exceeds admitted DEVICE or pinned budgets");
    return LIE_OK;
}
lie_status lie_cuda_logprob_capture_create(lie_cuda_memory *memory,lie_cuda_completion *completion,const lie_cuda_logprob_capture_options *o,
    const lie_cuda_logprob_lse_bundle *bundle,lie_cuda_logprob_capture **out,lie_error *e) {
    if(!memory || !completion || !o || !out || *out || o->abi_version!=1 || o->struct_bytes!=sizeof(*o) || !o->columns ||
       !o->max_tokens || o->max_tokens>65535 || !o->max_source_rows || o->max_source_rows>65535 || !bundle ||
       bundle->columns!=o->columns || bundle->stride!=o->columns)return fail(e,LIE_INVALID,"Invalid original logprob capture admission");
    lie_cuda_logprob_lse_sizes l;TRY(lie_cuda_logprob_lse_plan(bundle,1,&l,e));
    uint32_t maximum=o->max_tokens<l.original_width?o->max_tokens:l.original_width,k=o->top<o->columns?o->top:o->columns;
    uint64_t metadata=sizeof(lie_cuda_logprob_capture)+(uint64_t)o->max_tokens*20;
    metadata=(metadata+7)&~UINT64_C(7);metadata+=(uint64_t)maximum*sizeof(lie_probability_observation);
    metadata=(metadata+_Alignof(profile)-1)&~(uint64_t)(_Alignof(profile)-1);
    metadata+=(uint64_t)(k?maximum:0)*sizeof(profile);
    if(metadata>SIZE_MAX-lie_cuda_logprob_lse_storage() || metadata+lie_cuda_logprob_lse_storage()>o->metadata_budget_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Original logprob capture exceeds admitted metadata budget");
    lie_cuda_completion_state state;TRY(lie_cuda_completion_snapshot(completion,&state,e));
    if(state.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original logprob admission requires an idle completion");
    int device;TRY(result(cudaGetDevice(&device),e));lie_cuda_logprob_capture *p=calloc(1,(size_t)metadata);
    if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original logprob capture metadata");
    *out=p;p->owner=pthread_self();p->device=device;p->memory=memory;p->completion=completion;p->options=*o;p->bundle=bundle;p->k=k;
    p->state.phase=LIE_LCAP_FAILED;p->sizes=(lie_cuda_logprob_capture_sizes){0,0,metadata+lie_cuda_logprob_lse_storage(),o->columns,o->top,k,maximum,o->max_tokens,o->max_source_rows};
    p->positions=(uint64_t *)(p+1);p->rows=(int64_t *)(p->positions+o->max_tokens);p->tokens=(int32_t *)(p->rows+o->max_tokens);
    p->observations=(lie_probability_observation *)(((uintptr_t)(p->tokens+o->max_tokens)+7)&~(uintptr_t)7);
    p->profiles=k?(profile *)(((uintptr_t)(p->observations+maximum)+_Alignof(profile)-1)&~(uintptr_t)(_Alignof(profile)-1)):NULL;
    TRY(lie_cuda_memory_pin(memory,&p->stream,e));p->pinned=1;void *stream;TRY(lie_cuda_completion_stream(completion,&stream,e));
    if(stream!=p->stream)return fail(e,LIE_INVALID,"Original logprob capture completion uses another queue");
    int sm,registers,blocks,grid_y;TRY(result(cudaDeviceGetAttribute(&sm,cudaDevAttrMultiProcessorCount,device),e));
    TRY(result(cudaDeviceGetAttribute(&registers,cudaDevAttrMaxRegistersPerMultiprocessor,device),e));TRY(result(cudaDeviceGetAttribute(&blocks,cudaDevAttrMaxBlocksPerMultiprocessor,device),e));
    TRY(result(cudaDeviceGetAttribute(&grid_y,cudaDevAttrMaxGridDimY,device),e));
    if(sm<=0 || registers<=0 || blocks<=0 || grid_y<=0)return fail(e,LIE_BACKEND_FAILED,"Invalid original logprob capture hardware attributes");
    p->max_grid_y=(uint32_t)grid_y;p->hardware=(lie_cuda_topk_device){(uint32_t)sm,(uint32_t)registers,(uint32_t)blocks};TRY(prepare(p,e));
    TRY(lie_cuda_logprob_lse_create(memory,bundle,lie_cuda_logprob_lse_storage(),&p->lse,e));
    void *arena=NULL;lie_status r=lie_cuda_memory_allocate(memory,p->sizes.device_bytes,&arena,e);p->arena=(lie_cuda_span){arena,arena?p->sizes.device_bytes:0};TRY(r);
    void *pinned=NULL;cudaError_t ce=cudaMallocHost(&pinned,(size_t)p->sizes.pinned_bytes);p->host=(lie_cuda_span){pinned,pinned?p->sizes.pinned_bytes:0};TRY(result(ce,e));
    p->state.phase=LIE_LCAP_IDLE;return LIE_OK;
}
lie_status lie_cuda_logprob_capture_sizes_get(lie_cuda_logprob_capture *p,lie_cuda_logprob_capture_sizes *out,lie_error *e) {
    TRY(owner(p,0,e));if(!external(p,out,sizeof(*out),_Alignof(lie_cuda_logprob_capture_sizes)))return fail(e,LIE_INVALID,"Invalid original logprob capture sizes destination");*out=p->sizes;return LIE_OK;
}
lie_status lie_cuda_logprob_capture_binding(lie_cuda_logprob_capture *p,lie_cuda_memory *memory,lie_cuda_completion *completion,uint32_t V,uint32_t n,uint32_t source,lie_probabilities *collector,lie_error *e) {
    TRY(owner(p,0,e));
    if(p->state.phase!=LIE_LCAP_IDLE || p->memory!=memory || p->completion!=completion || V!=p->options.columns ||
       !n || n>p->options.max_tokens || !source || source>p->options.max_source_rows || !collector)
        return fail(e,LIE_INVALID,"Original logprob capture binding differs from admitted inference");
    lie_probabilities_status s;uint32_t vocabulary;TRY(lie_probabilities_snapshot(collector,&s,e));TRY(lie_probabilities_vocabulary(collector,&vocabulary,e));
    if(vocabulary!=V || s.top!=p->options.top || s.top_capacity!=p->k)return fail(e,LIE_INVALID,"Original logprob collector differs from admitted capture");
    return LIE_OK;
}
static lie_status copied(lie_cuda_logprob_capture *p,lie_cuda_span destination,lie_cuda_span source,uint64_t n,enum cudaMemcpyKind kind,lie_error *e) {
    TRY(result(cudaMemcpyAsync(destination.data,source.data,(size_t)n,kind,p->stream),e));return result(cudaGetLastError(),e);
}
static lie_cuda_logprob_pointwise_args point(lie_cuda_logprob_capture *p,uint32_t op,uint32_t n,uint32_t columns,lie_cuda_span in,lie_cuda_span other,lie_cuda_span out) {
    lie_cuda_logprob_pointwise_args a={.abi_version=1,.struct_bytes=sizeof(a),.op=op,.rows=n,.columns=columns,.stream=p->stream,
        .inputs={in,other,{0}},.output=out,.guard=p->guard};if(op==LIE_LPOINT_F32_SUB_ROWS)a.broadcast[1]=LIE_LPOINT_ROWS;return a;
}
static lie_status arm(lie_cuda_logprob_capture *p,lie_error *e) {
    TRY(copied(p,host(p,p->host_guard,4),p->guard,4,cudaMemcpyDeviceToHost,e));return lie_cuda_completion_arm(p->completion,&p->ticket,e);
}
static lie_cuda_span source(lie_cuda_logprob_capture *p) {
    uint64_t bytes=(uint64_t)p->state.current_batch*p->options.columns*2;
    return p->selected?lane(p,SELECTED,bytes):(lie_cuda_span){(char *)p->logits.data+(uint64_t)p->state.completed*p->options.columns*2,bytes};
}
static lie_status gather_score(lie_cuda_logprob_capture *p,uint32_t columns,lie_cuda_span indices,lie_error *e) {
    uint32_t n=p->state.current_batch;uint64_t elements=(uint64_t)n*columns;
    lie_cuda_gather_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=n,.source_columns=p->options.columns,.columns=columns,.stream=p->stream,
        .input=source(p),.indices=indices,.output=lane(p,GATHER,elements*2),.guard=p->guard};
    lie_cuda_logprob_pointwise_args cast=point(p,LIE_LPOINT_BF16_F32,n,columns,a.output,(lie_cuda_span){0},lane(p,CAST,elements*4));
    lie_cuda_logprob_pointwise_args sub=point(p,LIE_LPOINT_F32_SUB_ROWS,n,columns,cast.output,lane(p,LSE,(uint64_t)n*4),lane(p,SCORE,elements*4));
    lie_cuda_gather_sizes g;lie_cuda_logprob_pointwise_sizes c,s;
    TRY(lie_cuda_gather_bf16_validate(&a,&g,e));TRY(lie_cuda_logprob_pointwise_validate(&cast,&c,e));TRY(lie_cuda_logprob_pointwise_validate(&sub,&s,e));
    TRY(lie_cuda_gather_bf16_enqueue(&a,e));TRY(lie_cuda_logprob_pointwise_enqueue(&cast,e));return lie_cuda_logprob_pointwise_enqueue(&sub,e);
}
static lie_status chosen(lie_cuda_logprob_capture *p,lie_error *e) {
    uint32_t at=p->state.completed,n=p->state.accepted-at;if(n>p->sizes.maximum_batch)n=p->sizes.maximum_batch;p->state.current_batch=n;
    int64_t *ids=host(p,p->host_tokens,(uint64_t)n*8).data;for(uint32_t i=0;i<n;++i)ids[i]=p->tokens[at+i];
    p->needs_drain=1;
    if(p->selected) {
        lie_cuda_span h=host(p,p->host_rows,(uint64_t)n*8);memcpy(h.data,p->rows+at,(size_t)n*8);
        lie_cuda_logprob_rows_args select={.abi_version=1,.struct_bytes=sizeof(select),.source_rows=p->source_rows,.rows=n,.columns=p->options.columns,
            .multiprocessors=p->hardware.multiprocessors,.stream=p->stream,.input=p->logits,.indices=lane(p,ROW_IDS,(uint64_t)n*8),
            .output=lane(p,SELECTED,(uint64_t)n*p->options.columns*2),.guard=p->guard};
        uint32_t small=n<=16 && (uint64_t)p->source_rows*p->options.columns<INT32_MAX && (uint64_t)n*p->options.columns<INT32_MAX;
        lie_cuda_logprob_rows_gather_args gather={.abi_version=1,.struct_bytes=sizeof(gather),.max_grid_y=p->max_grid_y,.source=select};
        if(small){lie_cuda_logprob_rows_sizes z;TRY(lie_cuda_logprob_rows_validate(&select,&z,e));}
        else {lie_cuda_logprob_rows_gather_sizes z;TRY(lie_cuda_logprob_rows_gather_validate(&gather,&z,e));}
        TRY(copied(p,select.indices,h,(uint64_t)n*8,cudaMemcpyHostToDevice,e));
        TRY(small?lie_cuda_logprob_rows_enqueue(&select,e):lie_cuda_logprob_rows_gather_enqueue(&gather,e));
    }
    lie_cuda_logprob_lse_sizes z;TRY(lie_cuda_logprob_lse_plan(p->bundle,n,&z,e));
    TRY(lie_cuda_logprob_lse_enqueue(p->lse,n,source(p),lane(p,PARTS,z.parts_bytes),lane(p,LSE,z.lse_bytes),e));
    TRY(copied(p,lane(p,TOKEN_IDS,(uint64_t)n*8),host(p,p->host_tokens,(uint64_t)n*8),(uint64_t)n*8,cudaMemcpyHostToDevice,e));
    TRY(gather_score(p,1,lane(p,TOKEN_IDS,(uint64_t)n*8),e));
    TRY(copied(p,host(p,p->host_chosen,(uint64_t)n*4),lane(p,SCORE,(uint64_t)n*4),(uint64_t)n*4,cudaMemcpyDeviceToHost,e));
    TRY(arm(p,e));p->state.phase=LIE_LCAP_CHOSEN;return LIE_OK;
}
static lie_status alternatives(lie_cuda_logprob_capture *p,lie_error *e) {
    uint32_t n=p->state.current_batch,k=p->k;lie_cuda_logprob_keys_args keys={.abi_version=1,.struct_bytes=sizeof(keys),.rows=n,.columns=p->options.columns,
        .stream=p->stream,.logits=source(p),.guard=p->guard};lie_cuda_logprob_keys_sizes kz;TRY(lie_cuda_logprob_keys_plan(n,p->options.columns,&kz,e));
    for(uint32_t i=0;i<LIE_LKEY_ROLES;++i)keys.roles[i]=lane(p,KEY0+i,kz.bytes[i]);
    lie_cuda_topk_sizes ks;TRY(lie_cuda_topk_i64_plan(n,p->options.columns,k,1,&p->hardware,&ks,e));
    const profile *profile=p->profiles+n-1;lie_cuda_sort_sizes sz;TRY(lie_cuda_sort_plan(n,k,8,1,mode(p),profile->sort.minimum_grid,&sz,e));
    lie_cuda_topk_order_args a={.abi_version=1,.struct_bytes=sizeof(a),.scalar_bytes=8,
        .selection={.abi_version=1,.struct_bytes=sizeof(lie_cuda_topk_args),.rows=n,.columns=p->options.columns,.k=k,.largest=1,.device=p->hardware,.stream=p->stream,
            .input=keys.roles[LIE_LKEY_KEYS],.values=lane(p,KVALUES,ks.values_bytes),.indices=lane(p,KIDS,ks.indices_bytes),.scratch=lane(p,KSCRATCH,ks.scratch_bytes),
            .scan_scratch=lane(p,KSCAN,ks.multiblock?(profile->scan.bytes?profile->scan.bytes:1):0),.guard=p->guard,.scan=profile->scan},
        .sort={.abi_version=1,.struct_bytes=sizeof(lie_cuda_sort_args),.rows=n,.columns=k,.scalar_bytes=8,.descending=1,.mode=mode(p),.stream=p->stream,
            .input=mode(p)?lane(p,KVALUES,ks.values_bytes):(lie_cuda_span){0},.values=mode(p)?lane(p,SVALUES,sz.values_bytes):lane(p,KVALUES,ks.values_bytes),
            .indices=mode(p)?lane(p,SIDS,sz.indices_bytes):lane(p,KIDS,ks.indices_bytes),.scratch=lane(p,SSCRATCH,sz.scratch_bytes),
            .primary_scratch=lane(p,SPRIMARY,mode(p)?(profile->sort.primary_bytes?profile->sort.primary_bytes:1):0),
            .segment_scratch=lane(p,SSEGMENT,sz.kind==LIE_CUDA_SORT_FULL_SEGMENTS?(profile->sort.segment_bytes?profile->sort.segment_bytes:1):0),.guard=p->guard,.sdk=profile->sort},
        .gathered_indices=lane(p,GATHERED,mode(p)?ks.indices_bytes:0)};
    lie_cuda_topk_order_sizes order;TRY(lie_cuda_logprob_keys_validate(&keys,&kz,e));TRY(lie_cuda_topk_order_i64_validate(&a,&order,e));
    if(ks.multiblock)TRY(lie_cuda_topk_scan_check(&profile->scan,e));
    if(sz.kind!=LIE_CUDA_SORT_IDENTITY)TRY(lie_cuda_sort_sdk_check(&profile->sort,e));
    TRY(lie_cuda_logprob_keys_enqueue(&keys,e));TRY(lie_cuda_topk_order_i64_enqueue(&a,e));TRY(gather_score(p,k,a.selection.indices,e));
    TRY(copied(p,host(p,p->host_scores,(uint64_t)n*k*4),lane(p,SCORE,(uint64_t)n*k*4),(uint64_t)n*k*4,cudaMemcpyDeviceToHost,e));
    TRY(arm(p,e));p->state.phase=LIE_LCAP_SCORES;return LIE_OK;
}
lie_status lie_cuda_logprob_capture_begin(lie_cuda_logprob_capture *p,lie_cuda_span logits,uint32_t source_rows,const int32_t *tokens,
    const uint64_t *positions,const int64_t *rows,uint32_t n,lie_cuda_span guard,lie_probabilities *collector,lie_error *e) {
    TRY(owner(p,0,e));TRY(lie_cuda_logprob_capture_binding(p,p->memory,p->completion,p->options.columns,n,source_rows,collector,e));
    uint64_t input=(uint64_t)source_rows*p->options.columns*2;
    if(logits.bytes<input || guard.bytes<4 || !external(p,logits.data,input,16) || !external(p,guard.data,4,4) ||
       !external(p,tokens,(uint64_t)n*4,4) || !external(p,positions,(uint64_t)n*8,8) || (rows && !external(p,rows,(uint64_t)n*8,8)) ||
       (!rows && source_rows!=n) || overlap(logits.data,input,guard.data,4))return fail(e,LIE_INVALID,"Invalid original logprob capture source or HOST metadata");
    if(!rows && ((uint64_t)p->sizes.maximum_batch*p->options.columns*2)%16 && n>p->sizes.maximum_batch)return fail(e,LIE_INVALID,"Original direct logprob chunks violate artifact pointer alignment");
    for(uint32_t i=0;i<n;++i)if(tokens[i]<0 || (uint32_t)tokens[i]>=p->options.columns || (rows && (rows[i]<0 || (uint64_t)rows[i]>=source_rows)))
        return fail(e,LIE_INVALID,"Original logprob capture token or source index is out of range");
    lie_cuda_completion_state state;TRY(lie_cuda_completion_snapshot(p->completion,&state,e));if(state.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original logprob capture completion is active");
    if(p->captures==UINT64_MAX || p->chunks>UINT64_MAX-n || p->frontiers>UINT64_MAX-(uint64_t)n*(p->k?3:1))return fail(e,LIE_RESOURCE_LIMIT,"Original logprob capture counters are exhausted");
    TRY(lie_probabilities_hold(collector,e));p->collector=collector;p->state.collector_retained=1;
    memcpy(p->tokens,tokens,(size_t)n*4);memcpy(p->positions,positions,(size_t)n*8);if(rows)memcpy(p->rows,rows,(size_t)n*8);
    p->logits=(lie_cuda_span){logits.data,input};p->guard=(lie_cuda_span){guard.data,4};p->source_rows=source_rows;p->selected=rows!=NULL;
    p->state.accepted=n;p->state.completed=p->state.current_batch=0;p->state.phase=LIE_LCAP_FAILED;
    lie_status r=chosen(p,e);if(r!=LIE_OK)p->state.phase=LIE_LCAP_FAILED;return r;
}
static lie_status collected(lie_cuda_logprob_capture *p,lie_error *e) {
    uint32_t n=p->state.current_batch,at=p->state.completed,k=p->k;
    const float *chosen_values=host(p,p->host_chosen,(uint64_t)n*4).data,*scores=host(p,p->host_scores,(uint64_t)n*k*4).data;
    const int64_t *ids=host(p,p->host_ids,(uint64_t)n*k*8).data;
    for(uint32_t i=0;i<n;++i)p->observations[i]=(lie_probability_observation){p->positions[at+i],p->tokens[at+i],chosen_values[i],k,k,k?ids+(size_t)i*k:NULL,k?scores+(size_t)i*k:NULL};
    TRY(lie_probabilities_add(p->collector,p->observations,n,e));p->state.completed+=n;++p->chunks;
    if(p->state.completed<p->state.accepted)return chosen(p,e);
    p->needs_drain=0;p->state.phase=LIE_LCAP_READY;++p->captures;return LIE_OK;
}
lie_status lie_cuda_logprob_capture_observe(lie_cuda_logprob_capture *p,uint32_t *ready,lie_error *e) {
    TRY(owner(p,0,e));if(!external(p,ready,4,4))return fail(e,LIE_INVALID,"Invalid original logprob capture readiness destination");
    if(p->state.phase==LIE_LCAP_READY){*ready=1;return LIE_OK;}
    if(p->state.phase!=LIE_LCAP_CHOSEN && p->state.phase!=LIE_LCAP_SCORES && p->state.phase!=LIE_LCAP_IDS)return fail(e,LIE_INVALID,"Original logprob capture is not active");
    uint32_t done;lie_status r=lie_cuda_completion_observe(p->completion,p->ticket,&done,e);if(r!=LIE_OK){p->state.phase=LIE_LCAP_FAILED;return r;}if(!done){*ready=0;return LIE_OK;}
    r=lie_cuda_completion_retire(p->completion,p->ticket,e);if(r!=LIE_OK){p->state.phase=LIE_LCAP_FAILED;return r;}p->ticket=(lie_cuda_completion_ticket){0};
    if(*(const uint32_t *)host(p,p->host_guard,4).data){p->state.phase=LIE_LCAP_FAILED;return fail(e,LIE_BACKEND_FAILED,"Original logprob capture producer validation failed");}
    ++p->frontiers;
    if(p->state.phase==LIE_LCAP_CHOSEN)r=p->k?alternatives(p,e):collected(p,e);
    else if(p->state.phase==LIE_LCAP_SCORES) {
        uint64_t bytes=(uint64_t)p->state.current_batch*p->k*8;
        r=copied(p,host(p,p->host_ids,bytes),lane(p,KIDS,bytes),bytes,cudaMemcpyDeviceToHost,e);
        if(r==LIE_OK)r=arm(p,e);
        if(r==LIE_OK)p->state.phase=LIE_LCAP_IDS;
    } else r=collected(p,e);
    if(r!=LIE_OK){p->state.phase=LIE_LCAP_FAILED;return r;}*ready=p->state.phase==LIE_LCAP_READY;return LIE_OK;
}
static lie_status release_collector(lie_cuda_logprob_capture *p,lie_error *e) {
    if(p->state.collector_retained){TRY(lie_probabilities_release(p->collector,e));p->state.collector_retained=0;p->collector=NULL;}return LIE_OK;
}
lie_status lie_cuda_logprob_capture_take(lie_cuda_logprob_capture *p,lie_error *e) {
    TRY(owner(p,0,e));if(p->state.phase!=LIE_LCAP_READY || p->ticket.owner || p->needs_drain)return fail(e,LIE_INVALID,"Original logprob capture has not completed");
    TRY(release_collector(p,e));p->logits=p->guard=(lie_cuda_span){0};p->state.phase=LIE_LCAP_IDLE;return LIE_OK;
}
lie_status lie_cuda_logprob_capture_snapshot(lie_cuda_logprob_capture *p,lie_cuda_logprob_capture_status *out,lie_error *e) {
    TRY(owner(p,1,e));if(!external(p,out,sizeof(*out),_Alignof(lie_cuda_logprob_capture_status)))return fail(e,LIE_INVALID,"Invalid original logprob capture status destination");
    *out=p->state;out->captures=p->captures;out->chunks=p->chunks;out->host_frontiers=p->frontiers;return LIE_OK;
}
lie_status lie_cuda_logprob_capture_hold(lie_cuda_logprob_capture *p,lie_error *e) {
    TRY(owner(p,0,e));if(p->state.holds==UINT32_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original logprob capture holds exhausted");++p->state.holds;return LIE_OK;
}
lie_status lie_cuda_logprob_capture_release(lie_cuda_logprob_capture *p,lie_error *e) {
    TRY(owner(p,1,e));if(!p->state.holds)return fail(e,LIE_INVALID,"Original logprob capture is not retained");--p->state.holds;return LIE_OK;
}
lie_status lie_cuda_logprob_capture_abort(lie_cuda_logprob_capture *p,lie_error *e) {
    TRY(owner(p,1,e));if(p->needs_drain) {
        TRY(result(cudaStreamSynchronize(p->stream),e));
        if(p->ticket.owner) {
            lie_cuda_completion_state state;TRY(lie_cuda_completion_snapshot(p->completion,&state,e));
            if(state.phase!=LIE_CUDA_COMPLETION_FAILED){uint32_t done;TRY(lie_cuda_completion_observe(p->completion,p->ticket,&done,e));
                if(!done)return fail(e,LIE_BACKEND_FAILED,"Drained original logprob capture is not ready");
                TRY(lie_cuda_completion_retire(p->completion,p->ticket,e));
                }
        }
    }
    TRY(release_collector(p,e));p->needs_drain=0;p->ticket=(lie_cuda_completion_ticket){0};p->logits=p->guard=(lie_cuda_span){0};p->state.phase=LIE_LCAP_FAILED;return LIE_OK;
}
lie_status lie_cuda_logprob_capture_close(lie_cuda_logprob_capture **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing original logprob capture close handle");
    lie_cuda_logprob_capture *p=*out;
    if(!p)return LIE_OK;
    TRY(owner(p,1,e));
    if(p->state.holds || p->needs_drain || p->state.collector_retained || p->ticket.owner ||
       (p->state.phase!=LIE_LCAP_IDLE && p->state.phase!=LIE_LCAP_READY && p->state.phase!=LIE_LCAP_FAILED))return fail(e,LIE_INVALID,"Original logprob capture still owns active loans");
    TRY(lie_cuda_logprob_lse_close(&p->lse,e));
    if(p->arena.data){TRY(lie_cuda_memory_retire(p->memory,(lie_cache_buffer){p->arena.data,p->arena.bytes},e));p->arena=(lie_cuda_span){0};}
    if(p->host.data){TRY(result(cudaFreeHost(p->host.data),e));p->host=(lie_cuda_span){0};}
    if(p->pinned){TRY(lie_cuda_memory_unpin(p->memory,e));p->pinned=0;}free(p);*out=NULL;return LIE_OK;
}
