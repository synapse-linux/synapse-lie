/* SPDX-License-Identifier: MIT */
/* Real C contracts/owner, fake resident spans/runtime; NO numerical forward. */
#include "../src/cuda_qwen_graph_internal.h"
#include "../src/cuda_linear_internal.h"
#include "../src/cuda_attn_layer_internal.h"
#include "../src/cuda_qwen_state_internal.h"
#include "../src/cuda_qwen_cycle_internal.h"
#include "lie/cuda_qwen_cycle.h"
#include "qwen_model_fixture.h"
#include <cuda_runtime_api.h>
cudaError_t cudaGetLastError(void) { return cudaSuccess; }
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static int device,check_rejection=1;static unsigned pins,allocations,calls,fail_at,submitted,heads;static uintptr_t address=UINT64_C(0x100000000);
static const lie_qwen_model_weights *catalogue;
static int preparation_fixture,flow_config_fixture,shared_fixture;static unsigned private_streams,prepare_calls,readouts,boundary_flushes,finish_copies;
static lie_qwen_mlx_config flow_config;
static int multi_fixture,multi_decode;static unsigned multi_layers,prefill_layers,table_uploads,table_completions,table_queued,sync_calls;
static int storage_fixture;static uint32_t actual_capacity;
static void *host_pin;static size_t host_pin_bytes;
static struct { void *dst;const void *src;size_t bytes;unsigned char saved[8192]; } table_copy[2];
static lie_cuda_attn_multi_binding table_bindings[2];
static lie_cuda_hc_writeback_args branch_loan;static int branch_live;
static cudaStream_t private_stream=(void*)(uintptr_t)0x7000;
static lie_qwen_mlx_config preparation_config;
const lie_qwen_mlx_config *__real_lie_qwen_model_weights_config(const lie_qwen_model_weights *);
const lie_qwen_mlx_config *__wrap_lie_qwen_model_weights_config(const lie_qwen_model_weights *w) {
    return preparation_fixture?&preparation_config:flow_config_fixture?&flow_config:__real_lie_qwen_model_weights_config(w);
}
const lie_qwen_layer_weights *__real_lie_qwen_model_weights_layer(const lie_qwen_model_weights *,uint32_t);
const lie_qwen_layer_weights *__wrap_lie_qwen_model_weights_layer(const lie_qwen_model_weights *w,uint32_t i) {
    return __real_lie_qwen_model_weights_layer(w,multi_fixture?1:i);
}
lie_status __real_lie_cuda_qwen_graph_plan(const lie_qwen_model_weights *,const lie_cuda_qwen_graph_options *,lie_cuda_qwen_graph_sizes *,lie_error *);
lie_status __wrap_lie_cuda_qwen_graph_plan(const lie_qwen_model_weights *w,const lie_cuda_qwen_graph_options *o,lie_cuda_qwen_graph_sizes *z,lie_error *e) {
    if(!preparation_fixture)return __real_lie_cuda_qwen_graph_plan(w,o,z,e);
    /* Independent ownership fixture: fake loans/plan, no large model forward.
     * The real owner must retire its private stream before these loans/pin. */
    uint64_t h=(uint64_t)o->max_rows*2560*4*2,pss=(uint64_t)o->max_rows*10*4*4;
    uint64_t residual=2*h+pss+16+4,logits=129*2,working=lie_cuda_hc_upmix_scratch_bytes();
    uint64_t logits_end=((residual+15)&~UINT64_C(15))+logits;
    *z=(lie_cuda_qwen_graph_sizes){((logits_end+15)&~UINT64_C(15))+working,working,residual,logits};return LIE_OK;
}
static lie_cuda_qwen_global_weights global;
static lie_cuda_qwen_layer_weights layers[2];static lie_cuda_qwen_ple_weights ple;
static lie_cuda_qwen_weights *store=(lie_cuda_qwen_weights*)(uintptr_t)0x1000;
static lie_cuda_qwen_state state;
static struct { void *dst;const void *src;size_t bytes; } pending;
static int fault(void) { return ++calls==fail_at; }
cudaError_t cudaThreadExchangeStreamCaptureMode(enum cudaStreamCaptureMode *mode) {
    assert(mode && *mode==cudaStreamCaptureModeRelaxed);return cudaSuccess;
}
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *out,unsigned flags) {
    assert(out && flags==cudaEventDisableTiming);if(fault())return cudaErrorUnknown;
    *out=malloc(1);assert(*out);return cudaSuccess;
}
cudaError_t cudaEventRecord(cudaEvent_t event,cudaStream_t stream) {
    assert(event && stream);return fault()?cudaErrorUnknown:cudaSuccess;
}
cudaError_t cudaEventQuery(cudaEvent_t event) {
    assert(event);return fault()?cudaErrorUnknown:cudaSuccess;
}
cudaError_t cudaEventSynchronize(cudaEvent_t event) {
    assert(event);return fault()?cudaErrorUnknown:cudaSuccess;
}
cudaError_t cudaEventDestroy(cudaEvent_t event) {
    assert(event);if(fault())return cudaErrorUnknown;free(event);return cudaSuccess;
}
void *__real_calloc(size_t,size_t);
void *__wrap_calloc(size_t n,size_t m) { return fault()?NULL:__real_calloc(n,m); }
static lie_cuda_span fake(uint64_t n) { if(!n)return (lie_cuda_span){0};address=(address+15)&~(uintptr_t)15;lie_cuda_span s={(void*)address,n};address+=n;return s; }
static lie_cuda_qwen_matrix matrix(lie_affine4_layout l) { return (lie_cuda_qwen_matrix){l,fake(l.words_bytes),fake(l.biases_offset-l.scales_offset),fake(l.bytes-l.biases_offset)}; }
static lie_cuda_qwen_hc_weights hc(const lie_qwen_hc_weights *w) { lie_qwen_hc_weight_layout l;assert(lie_qwen_hc_weights_layout(w,&l,NULL)==LIE_OK);return (lie_cuda_qwen_hc_weights){.down=matrix(l.down_frag),.up=matrix(l.up_frag),.scale=fake(l.scale_bytes),.down_tiled=matrix(l.down_tiled),.up_tiled=matrix(l.up_tiled)}; }
static void weights(const lie_qwen_model_weights *host) {
    catalogue=host;lie_qwen_io_weight_layout l;assert(lie_qwen_io_weights_layout(lie_qwen_model_weights_io(host),&l,NULL)==LIE_OK);
    global=(lie_cuda_qwen_global_weights){.embedding=matrix(l.embedding_raw),.head=matrix(l.head_frag),.mixer=hc(lie_qwen_model_weights_mixer(host))};
    for(unsigned i=0;i<2;++i) {
        const lie_qwen_layer_weights *h=lie_qwen_model_weights_layer(host,i);lie_cuda_qwen_layer_weights *w=&layers[i];w->hc[0]=hc(h->hc[0]);w->hc[1]=hc(h->hc[1]);
        w->branch=(lie_cuda_qwen_branch_weights){.input=matrix(i?h->attention_layout.input_frag:h->gdn_layout.input_frag),.output=matrix(i?h->attention_layout.output_frag:h->gdn_layout.output_frag),.parameters=fake(i?h->attention_layout.parameter_bytes:h->gdn_layout.parameter_bytes)};
        w->router=fake(h->moe_layout.router_bytes);w->gate_up=fake(h->moe_layout.gate_up_expert_bytes*h->moe_layout.experts);w->down=fake(h->moe_layout.down_expert_bytes*h->moe_layout.experts);
    }
    lie_qwen_ple_weight_layout p;assert(lie_qwen_ple_weights_layout(lie_qwen_model_weights_ple(host,0),&p,NULL)==LIE_OK);ple=(lie_cuda_qwen_ple_weights){.key=matrix(p.key_frag),.value=matrix(p.value_frag),.parameters=fake(p.parameter_bytes),.embedding_scale=1.f};
}
cudaError_t cudaGetDevice(int *p) { if(fault())return cudaErrorUnknown;*p=device;return cudaSuccess; }
const char *cudaGetErrorString(cudaError_t e) { (void)e;return "Injected graph runtime failure"; }
cudaError_t cudaMalloc(void **p,size_t n) { if(fault())return cudaErrorUnknown;*p=malloc(n);assert(*p);++allocations;return cudaSuccess; }
cudaError_t cudaFree(void *p) { assert(!pending.bytes && !table_queued && (!private_streams || shared_fixture));if(fault())return cudaErrorUnknown;free(p);--allocations;return cudaSuccess; }
cudaError_t cudaMallocHost(void **p,size_t n) {
    assert(multi_fixture && !host_pin);if(fault())return cudaErrorUnknown;
    *p=host_pin=malloc(n);assert(*p);host_pin_bytes=n;memset(*p,0x5c,n);++allocations;return cudaSuccess;
}
cudaError_t cudaFreeHost(void *p) {
    assert(p==host_pin && !table_queued && !pending.bytes && !state.status.holds && (!private_streams || shared_fixture));
    if(fault())return cudaErrorUnknown;
    free(p);host_pin=NULL;host_pin_bytes=0;--allocations;return cudaSuccess;
}
cudaError_t cudaMemcpyAsync(void *d,const void *s,size_t n,int kind,cudaStream_t stream) {
    assert(stream==state.stream && kind==cudaMemcpyHostToDevice);if(fault())return cudaErrorUnknown;
    uintptr_t at=(uintptr_t)s,base=(uintptr_t)host_pin;
    if(host_pin && at>=base && at-base<host_pin_bytes) {
        assert(table_queued<2 && n<=sizeof(table_copy[0].saved) && n<=host_pin_bytes-(at-base));
        table_copy[table_queued].dst=d;table_copy[table_queued].src=s;table_copy[table_queued].bytes=n;
        memcpy(table_copy[table_queued].saved,s,n);++table_queued;++table_uploads;return cudaSuccess;
    }
    assert(!pending.bytes);pending.dst=d;pending.src=s;pending.bytes=n;return cudaSuccess;
}
cudaError_t cudaStreamSynchronize(cudaStream_t stream) {
    assert(stream==state.stream || (private_streams && stream==private_stream));++sync_calls;if(fault())return cudaErrorUnknown;
    for(unsigned i=0;i<table_queued;++i) {
        assert(!memcmp(table_copy[i].src,table_copy[i].saved,table_copy[i].bytes));
        memcpy(table_copy[i].dst,table_copy[i].src,table_copy[i].bytes);++table_completions;
    }
    table_queued=0;if(pending.bytes)memcpy(pending.dst,pending.src,pending.bytes);pending.bytes=0;return cudaSuccess;
}
/* Only the explicit preparation-ownership fixture permits these operations. */
cudaError_t cudaDeviceGetAttribute(int *out,int attr,int dev) {
    assert(dev==device);if(fault())return cudaErrorUnknown;
    if(attr==cudaDevAttrComputeCapabilityMajor)*out=preparation_fixture?12:11;
    else if(attr==cudaDevAttrComputeCapabilityMinor)*out=preparation_fixture?1:0;
    else if(attr==cudaDevAttrMultiProcessorCount)*out=48;
    else { assert(attr==cudaDevAttrMaxThreadsPerMultiProcessor);*out=1536; }
    return cudaSuccess;
}
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *stream,unsigned flags) {
    assert((preparation_fixture || shared_fixture) && flags==cudaStreamNonBlocking && !private_streams);
    if(fault())return cudaErrorUnknown;
    *stream=private_stream;++private_streams;return cudaSuccess;
}
cudaError_t cudaStreamDestroy(cudaStream_t stream) {
    assert((preparation_fixture || shared_fixture) && private_streams==1 && stream==private_stream && !pending.bytes);
    if(fault())return cudaErrorUnknown;
    --private_streams;return cudaSuccess;
}
lie_status lie_cuda_hc_write_norm_prepare(int dev,int major,int minor,uint32_t sms,uint32_t threads,void *stream,lie_cuda_span scratch,lie_cuda_hc_write_norm_qualification *q,lie_error *e) {
    (void)e;assert(dev==device && scratch.bytes>=lie_cuda_hc_write_norm_scratch_bytes());
    if(fault())return LIE_BACKEND_FAILED;
    *q=(lie_cuda_hc_write_norm_qualification){0};
    if(preparation_fixture) { assert(major==12 && minor==1 && sms==48 && threads==1536 && stream==private_stream && private_streams==1);++prepare_calls;q->passed=q->checked=1; }
    else assert(major==11 && !minor && !sms && !threads && stream==(shared_fixture?private_stream:NULL));
    return LIE_OK;
}
lie_status lie_cuda_hc_upmix_prepare(int dev,int major,int minor,uint32_t sms,uint32_t threads,void *stream,lie_cuda_span scratch,lie_cuda_hc_upmix_qualification *q,lie_error *e) {
    (void)e;assert(preparation_fixture && dev==device && major==12 && minor==1 && sms==48 && threads==1536 && stream==private_stream && private_streams==1);
    assert(scratch.data && scratch.bytes==lie_cuda_hc_upmix_scratch_bytes());++prepare_calls;
    if(fault())return LIE_BACKEND_FAILED;
    *q=(lie_cuda_hc_upmix_qualification){.passed=1,.checked=1};return LIE_OK;
}
lie_status lie_cuda_qwen_weights_snapshot(lie_cuda_qwen_weights *w,lie_cuda_qwen_weight_state *s,lie_error *e) { (void)e;assert(w==store);*s=(lie_cuda_qwen_weight_state){.ready=1};return LIE_OK; }
lie_status lie_cuda_qwen_weights_pin(lie_cuda_qwen_weights *w,lie_error *e) { (void)e;assert(w==store);if(fault())return LIE_BACKEND_FAILED;++pins;return LIE_OK; }
lie_status lie_cuda_qwen_weights_unpin(lie_cuda_qwen_weights *w,lie_error *e) { (void)e;assert(w==store && pins);if(fault())return LIE_BACKEND_FAILED;--pins;return LIE_OK; }
const lie_qwen_model_weights *lie_cuda_qwen_weights_catalogue(const lie_cuda_qwen_weights *w) { assert(w==store);return catalogue; }
const lie_cuda_qwen_global_weights *lie_cuda_qwen_weights_global(const lie_cuda_qwen_weights *w) { assert(w==store && pins);return fault()?NULL:&global; }
const lie_cuda_qwen_layer_weights *lie_cuda_qwen_weights_layer(const lie_cuda_qwen_weights *w,uint32_t i) { assert(w==store && pins && i<2);return fault()?NULL:&layers[multi_fixture?1:i]; }
const lie_cuda_qwen_ple_weights *lie_cuda_qwen_weights_ple(const lie_cuda_qwen_weights *w,uint32_t i) { assert(w==store && pins && i==0);return fault()?NULL:&ple; }
lie_status lie_cuda_gdn_prepare(lie_cuda_gdn_launch *p,lie_error *e) { (void)e;if(fault())return LIE_BACKEND_FAILED;*p=(lie_cuda_gdn_launch){1,sizeof(*p),48,0};return LIE_OK; }
lie_status lie_cuda_experts_prepare(lie_cuda_expert_launch *p,lie_error *e) { (void)e;if(fault())return LIE_BACKEND_FAILED;*p=(lie_cuda_expert_launch){1,sizeof(*p),128,128,0};return LIE_OK; }
lie_status lie_cuda_experts_prepare_shared(lie_kernel_setup *setup,lie_cuda_expert_launch *p,lie_error *e) {(void)setup;return lie_cuda_experts_prepare(p,e);}
lie_status lie_cuda_qwen_state_snapshot(lie_cuda_qwen_state *s,lie_cuda_qwen_state_status *out,lie_error *e) { (void)e;assert(s==&state);*out=s->status;return LIE_OK; }
/* Legacy cases stay separate. The original selection fixture uses attention
 * layers only, with fake cache/weight loans and no numerical forward. */
lie_status lie_cuda_qwen_cycle_begin(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,uint32_t mode,uint32_t *selected,lie_error *e){(void)t;(void)e;assert(s==&state && (!!s->cycle==multi_fixture));multi_decode=multi_fixture && !mode;*selected=(uint32_t)multi_fixture;return LIE_OK;}
lie_status lie_cuda_qwen_cycle_layer(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,uint32_t li,const lie_cuda_gdn_cycle_weights *w,lie_cuda_gdn_round_args *out,lie_error *e){(void)s;(void)t;(void)li;(void)w;(void)out;(void)e;assert(0);return LIE_INVALID;}
lie_status lie_qwen_cycle_binding(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,lie_cuda_gdn_cycle **out,lie_pending_rows_ticket *pending,lie_error *e){(void)s;(void)t;(void)out;(void)pending;(void)e;assert(0);return LIE_INVALID;}
lie_status lie_cuda_linear_cycle_enqueue(const lie_cuda_linear_cycle_args *a,lie_cuda_gdn_cycle *c,lie_pending_rows_ticket t,uint32_t li,const lie_cuda_hc_writeback_args *in,const lie_cuda_hc_prompt_profile p[2],uint32_t q,lie_cuda_span g,lie_cuda_hc_writeback_args *out,lie_error *e){(void)a;(void)c;(void)t;(void)li;(void)in;(void)p;(void)q;(void)g;(void)out;(void)e;assert(0);return LIE_INVALID;}
lie_status lie_cuda_qwen_state_cache_capacity(lie_cuda_qwen_state *s,uint32_t *out,lie_error *e) { (void)e;assert(s==&state);*out=storage_fixture?actual_capacity:s->layout.cache_capacity;return LIE_OK; }
lie_status lie_cuda_qwen_state_cache_snapshot(lie_cuda_qwen_state *s,lie_cuda_qwen_cache_status *out,lie_error *e) { (void)e;assert(s==&state && storage_fixture);*out=(lie_cuda_qwen_cache_status){.capacity=actual_capacity,.limit=s->layout.cache_capacity};return LIE_OK; }
lie_status lie_cuda_qwen_state_configuration(lie_cuda_qwen_state *s,const lie_qwen_mlx_config **c,const lie_cuda_qwen_state_options **o,lie_error *e) { (void)e;assert(s==&state);*c=&s->config;*o=&s->options;return LIE_OK; }
lie_status lie_cuda_qwen_state_borrow(lie_cuda_qwen_state *s,lie_cuda_qwen_state_view *out,lie_error *e) { (void)e;assert(s==&state);*out=(lie_cuda_qwen_state_view){.stream=s->stream,.position={(char*)s->arena+s->layout.position.offset,4},.ids={(char*)s->arena+s->layout.ids.offset,s->layout.ids.bytes},.layers=s->layer,.ple=s->ple,.rows=s->status.rows,.current=s->status.current};return LIE_OK; }
lie_status lie_cuda_qwen_state_hold(lie_cuda_qwen_state *s,lie_error *e) { (void)e;assert(s==&state);if(fault())return LIE_BACKEND_FAILED;++s->status.holds;return LIE_OK; }
lie_status lie_cuda_qwen_state_release(lie_cuda_qwen_state *s,lie_error *e) { (void)e;assert(s==&state && s->status.holds);if(fault())return LIE_BACKEND_FAILED;--s->status.holds;return LIE_OK; }
lie_status lie_cuda_qwen_state_cancel(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,lie_error *e) { (void)e;assert(t.owner==s && s==&state);s->status.cancelled=1;return LIE_OK; }
lie_status lie_cuda_qwen_state_seal(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,lie_cuda_span flag,lie_error *e) { (void)e;assert(s==&state && t.owner==s && s->status.phase==LIE_QWEN_STATE_ACTIVE);if(fault()) { s->status.phase=LIE_QWEN_STATE_FAILED;return LIE_BACKEND_FAILED; }s->status.phase=LIE_QWEN_STATE_SEALED;if(!flag.data)s->status.cancelled=1;return LIE_OK; }
static lie_status operation_named(lie_status validation,const char *caller) { if(validation!=LIE_OK)fprintf(stderr,"Graph validation failed in %s: %u\n",caller,(unsigned)validation);assert(validation==LIE_OK);++submitted;return fault()?LIE_BACKEND_FAILED:LIE_OK; }
#define operation(validation) operation_named((validation),__func__)
lie_status lie_cuda_embedding_enqueue(const lie_cuda_embedding_args *a,lie_error *e) { if(multi_decode)assert(table_queued==2);lie_cuda_embedding_sizes z;return operation(lie_cuda_embedding_validate(a,&z,e)); }
lie_status lie_cuda_linear_layer_guard_enqueue(const lie_cuda_linear_layer_args *a,lie_cuda_span g,lie_error *e) { assert(a->moe.plan.prefill==1);return operation(lie_cuda_linear_layer_guard_validate(a,g,e)); }
lie_status lie_cuda_attn_layer_guard_enqueue(const lie_cuda_attn_layer_args *a,lie_cuda_span g,lie_error *e) { assert(a->moe.plan.prefill==1);return operation(lie_cuda_attn_layer_guard_validate(a,g,e)); }
lie_status lie_cuda_ple_enqueue(const lie_cuda_ple_args *a,lie_error *e) { return operation(lie_cuda_ple_validate(a,e)); }
lie_status lie_cuda_ple_prefix_enqueue(const lie_cuda_ple_args *a,uint32_t keep,lie_cuda_span out,lie_error *e) { return operation(lie_cuda_ple_prefix_validate(a,keep,out,e)); }
lie_status lie_cuda_head_enqueue(const lie_cuda_head_args *a,lie_error *e) { assert(!branch_live);++heads;return operation(lie_cuda_head_validate(a,e)); }
lie_status lie_cuda_linear_layer_prompt_guard_enqueue(const lie_cuda_linear_layer_args *a,const lie_cuda_hc_prompt_profile p[2],lie_cuda_span g,lie_error *e) { (void)a;(void)p;(void)g;(void)e;assert(0);return LIE_BACKEND_FAILED; }
lie_status lie_cuda_attn_layer_prompt_guard_enqueue(const lie_cuda_attn_layer_args *a,const lie_cuda_hc_prompt_profile p[2],lie_cuda_span g,lie_error *e) { (void)a;(void)p;(void)g;(void)e;assert(0);return LIE_BACKEND_FAILED; }
lie_status lie_cuda_linear_layer_write_norm_prompt_guard_enqueue(const lie_cuda_linear_layer_args *a,const lie_cuda_hc_prompt_profile p[2],uint32_t q,lie_cuda_span g,lie_error *e) { (void)a;(void)p;(void)q;(void)g;(void)e;assert(0);return LIE_BACKEND_FAILED; }
lie_status lie_cuda_attn_layer_write_norm_prompt_guard_enqueue(const lie_cuda_attn_layer_args *a,const lie_cuda_hc_prompt_profile p[2],uint32_t q,lie_cuda_span g,lie_error *e) { (void)a;(void)p;(void)q;(void)g;(void)e;assert(0);return LIE_BACKEND_FAILED; }
lie_status lie_cuda_head_prompt_enqueue(const lie_cuda_head_args *a,const lie_cuda_hc_prompt_profile *p,lie_error *e) { (void)a;(void)p;(void)e;assert(0);return LIE_BACKEND_FAILED; }
lie_status lie_cuda_linear_layer_deferred_enqueue(const lie_cuda_linear_layer_args *a,const lie_cuda_hc_writeback_args *incoming,
    const lie_cuda_hc_prompt_profile p[2],uint32_t qualified,lie_cuda_span guard,lie_cuda_hc_writeback_args *out,lie_error *e) {
    assert(a->moe.plan.prefill==1 && !qualified && !p[0].upmix && !p[1].upmix);
    assert(branch_live==(incoming!=NULL));if(incoming)assert(!memcmp(incoming,&branch_loan,sizeof(branch_loan)));
    lie_status r=operation(lie_cuda_linear_layer_deferred_validate(a,incoming,p,qualified,guard,e));
    if(r==LIE_OK) { lie_cuda_hc_writeback_args w[3];lie_cuda_linear_writebacks(a,w);*out=branch_loan=w[2];branch_live=1; }return r;
}
lie_status lie_cuda_attn_layer_deferred_enqueue(const lie_cuda_attn_layer_args *a,const lie_cuda_hc_writeback_args *incoming,
    const lie_cuda_hc_prompt_profile p[2],uint32_t qualified,lie_cuda_span guard,lie_cuda_hc_writeback_args *out,lie_error *e) {
    assert(!multi_fixture && !multi_decode && a->moe.plan.prefill==1 && !qualified && !p[0].upmix && !p[1].upmix);
    assert(branch_live==(incoming!=NULL));if(incoming)assert(!memcmp(incoming,&branch_loan,sizeof(branch_loan)));
    lie_status validation=lie_cuda_attn_layer_deferred_validate(a,incoming,p,qualified,guard,e);
    if(validation!=LIE_OK)fprintf(stderr,"Attention deferred validation: %s (rows=%u prefill=%u)\n",e->message,a->attention.prep.rows,a->moe.plan.prefill);
    lie_status r=operation(validation);
    if(r==LIE_OK) { lie_cuda_hc_writeback_args w[3];lie_cuda_attn_layer_writebacks(a,w);*out=branch_loan=w[2];branch_live=1; }return r;
}
lie_status lie_cuda_attn_layer_deferred_prefill_storage_enqueue(const lie_cuda_attn_layer_args *a,uint32_t capacity,
    const lie_cuda_hc_writeback_args *incoming,const lie_cuda_hc_prompt_profile p[2],uint32_t qualified,
    lie_cuda_span guard,lie_cuda_hc_writeback_args *out,lie_error *e) {
    assert(multi_fixture && !multi_decode && !table_queued && capacity==(storage_fixture?actual_capacity:state.layout.cache_capacity));
    assert(a->attention.prep.rows==state.status.rows && a->attention.tile_rows==(state.status.rows<256?state.status.rows:256));
    assert(a->attention.prep.capacity==state.layout.cache_capacity && a->attention.prep.context==state.status.position+state.status.rows);
    assert(!a->attention.output.output_f32 && !qualified && !p[0].upmix && !p[1].upmix && branch_live==(incoming!=NULL));
    if(incoming)assert(!memcmp(incoming,&branch_loan,sizeof(branch_loan)));
    lie_cuda_attention_sizes sizes;assert(lie_cuda_attention_storage_layout(&a->attention.attention,capacity,&sizes,e)==LIE_OK);
    assert(a->attention.attention.partial_o.bytes==sizes.partial_o && a->attention.attention.partial_m.bytes==sizes.partial_m);
    if(a->attention.prep.capacity<=2048)assert(!a->attention.index.scores.data && !a->attention.selection.scores.data);
    lie_status result=lie_cuda_attn_layer_deferred_prefill_storage_validate(a,capacity,incoming,p,qualified,guard,e);
    assert(result==LIE_OK);
    result=lie_cuda_attn_layer_prefill_pending_validate(a,capacity,incoming,p,guard,out,e);
    result=operation(result);
    if(result==LIE_OK) { lie_cuda_hc_writeback_args w[3];lie_cuda_attn_layer_writebacks(a,w);*out=branch_loan=w[2];branch_live=1;++prefill_layers; }
    return result;
}
static lie_status multi_enqueue(const lie_cuda_attn_layer_args *a,const lie_cuda_attn_multi_binding *b,const lie_cuda_attn_multi_storage_binding *storage,
    const lie_cuda_hc_writeback_args *incoming,const lie_cuda_hc_prompt_profile p[2],uint32_t qualified,
    lie_cuda_span guard,lie_cuda_hc_writeback_args *out,lie_error *e) {
    assert(multi_fixture && multi_decode && table_queued==2 && b->layer<2 && b->tables.layers==2 && b->tables.streams==1);
    assert(!a->attention.tile_rows && a->attention.prep.rows==state.status.rows && a->attention.index.rows==state.status.rows);
    lie_cuda_qmm_sizes projection;assert(lie_cuda_qmm_plan(&a->attention.output,&projection,e)==LIE_OK);
    assert(a->attention.output.output_f32==(projection.split_k>1) && branch_live==(incoming!=NULL));
    const lie_row_tables_segment *segment=b->tables.segments.data;
    assert(segment->first==state.status.position && segment->rows==state.status.rows);
    const lie_row_pointer_loan *loans=segment->pointers.data;
    for(unsigned i=0;i<2;++i) {
        const lie_cuda_qwen_layer_state *s=&state.layer[i];
        const lie_cuda_span cache[]={s->k,s->v,s->k_scales,s->v_scales,s->index_keys,s->pooled};
        for(unsigned f=0;f<6;++f)assert(loans[i*6+f].address==(uintptr_t)cache[f].data && loans[i*6+f].bytes==cache[f].bytes);
    }
    assert(b->device_ints.data==table_copy[0].dst && b->device_ints.bytes+(storage?4:0)==table_copy[0].bytes);
    assert(b->device_pointers.data==table_copy[1].dst && b->device_pointers.bytes==table_copy[1].bytes);
    const int32_t *ints=table_copy[0].src;unsigned r=state.status.rows;
    for(unsigned i=0;i<r;++i)assert(ints[i]==(int32_t)(segment->first+i) && !ints[r+i]);
    assert(ints[2*r]==(int32_t)segment->first && ints[2*r+1]==(int32_t)r);
    const uint64_t *pointers=table_copy[1].src;for(unsigned i=0;i<12;++i)assert(pointers[i]==loans[i].address);
    assert(a->attention.prep.capacity==state.layout.cache_capacity);
    if(storage) {
        assert(storage_fixture && storage->capacities.bytes==4 && *(const uint32_t*)storage->capacities.data==actual_capacity);
        assert(storage->device_capacities.data==(char*)table_copy[0].dst+b->device_ints.bytes && storage->device_capacities.bytes==4);
        uint32_t sealed;memcpy(&sealed,(const char*)table_copy[0].src+b->device_ints.bytes,4);assert(sealed==actual_capacity);
        lie_cuda_attention_sizes compact;assert(lie_cuda_attention_storage_layout(&a->attention.attention,actual_capacity,&compact,e)==LIE_OK);
        assert(a->attention.attention.partial_o.bytes==compact.partial_o && a->attention.attention.partial_m.bytes==compact.partial_m);
    } else assert(!storage_fixture);
    table_bindings[b->layer]=*b;
    lie_status validation=storage?lie_cuda_attn_layer_deferred_multi_storage_validate(a,storage,incoming,p,qualified,guard,e):
        lie_cuda_attn_layer_deferred_multi_validate(a,b,incoming,p,qualified,guard,e);
    if(validation!=LIE_OK)fprintf(stderr,"Multi validation: %s\n",e->message);
    if(storage && validation==LIE_OK)validation=lie_cuda_attn_layer_storage_pending_validate(a,storage,incoming,p,guard,out,e);
    lie_status result=operation(validation);
    if(result==LIE_OK) { lie_cuda_hc_writeback_args w[3];lie_cuda_attn_layer_writebacks(a,w);*out=branch_loan=w[2];branch_live=1;++multi_layers; }
    return result;
}
lie_status lie_cuda_attn_layer_deferred_multi_enqueue(const lie_cuda_attn_layer_args *a,const lie_cuda_attn_multi_binding *b,
    const lie_cuda_hc_writeback_args *incoming,const lie_cuda_hc_prompt_profile p[2],uint32_t qualified,
    lie_cuda_span guard,lie_cuda_hc_writeback_args *out,lie_error *e) {
    return multi_enqueue(a,b,NULL,incoming,p,qualified,guard,out,e);
}
lie_status lie_cuda_attn_layer_deferred_multi_storage_enqueue(const lie_cuda_attn_layer_args *a,const lie_cuda_attn_multi_storage_binding *b,
    const lie_cuda_hc_writeback_args *incoming,const lie_cuda_hc_prompt_profile p[2],uint32_t qualified,
    lie_cuda_span guard,lie_cuda_hc_writeback_args *out,lie_error *e) {
    return multi_enqueue(a,b->binding,b,incoming,p,qualified,guard,out,e);
}
lie_status lie_cuda_hc_writeback_guard_enqueue(const lie_cuda_hc_writeback_args *a,lie_cuda_span guard,lie_error *e) {
    assert(branch_live && a->mode==2 && a->h.data==a->hout.data && a->y.data==branch_loan.y.data && a->weights.data==branch_loan.weights.data && a->inject.data==branch_loan.inject.data);
    lie_status r=operation(lie_cuda_hc_writeback_guard_validate(a,guard,e));
    if(r==LIE_OK) { branch_live=0;++boundary_flushes; }return r;
}
lie_status lie_qwen_graph_copy_enqueue(lie_cuda_span input,lie_cuda_span output,uint64_t bytes,lie_cuda_span guard,void *stream,lie_error *e) {
    assert(stream==state.stream);
    lie_status r=lie_qwen_graph_copy_validate(input,output,bytes,guard,stream,e);assert(r==LIE_OK);
    if(input.data==output.data)return LIE_OK;
    r=operation(r);if(r==LIE_OK)++finish_copies;return r;
}
lie_status lie_cuda_ple_inplace_enqueue(const lie_cuda_ple_args *a,lie_error *e) {
    assert(!branch_live);return operation(lie_cuda_ple_inplace_validate(a,e));
}
lie_status lie_cuda_ple_inplace_prefix_enqueue(const lie_cuda_ple_args *a,uint32_t keep,lie_cuda_span out,lie_error *e) {
    assert(!branch_live);return operation(lie_cuda_ple_inplace_prefix_validate(a,keep,out,e));
}
lie_status lie_cuda_head_readout_enqueue(const lie_cuda_head_args *a,const lie_cuda_hc_prompt_profile *p,lie_error *e) {
    assert(!branch_live && a->mixer.rows==1);++readouts;return operation(lie_cuda_head_prompt_validate(a,p,e));
}
static void init_state_reserved(const lie_qwen_mlx_config *c,unsigned rows,unsigned bits,unsigned capacity,unsigned max_rows,unsigned reserve) {
    state=(lie_cuda_qwen_state){.config=*c,.options={capacity,max_rows,bits,0,0,0},.status={.rows=rows,.generation=1,.phase=LIE_QWEN_STATE_ACTIVE},.stream=(void*)(uintptr_t)0x2000};
    if(multi_fixture)state.cycle=(void*)1;
    assert(lie_cuda_qwen_state_layout_reserved(c,&state.options,reserve,&state.layout,NULL)==LIE_OK);state.arena=fake(state.layout.sizes.device_bytes).data;
#define S(region) ((region).bytes?(lie_cuda_span){(char*)state.arena+(region).offset,(region).bytes}:(lie_cuda_span){0})
    for(unsigned i=0;i<c->layers;++i) {
        lie_qwen_state_layer_layout *l=&state.layout.layer[i];lie_cuda_qwen_layer_state *v=&state.layer[i];
        for(unsigned j=0;j<2;++j) { v->recurrent[j]=S(l->recurrent[j]);v->convolution[j]=S(l->convolution[j]); }
#define P(name) v->name=S(l->name)
        P(k);P(v);P(k_scales);P(v_scales);P(index_keys);P(pooled);
#undef P
        /* State's public view omits quantization scales for the 16-bit KV
         * representation even though its reserved layout keeps sentinels. */
        if(!bits)v->k_scales=v->v_scales=(lie_cuda_span){0};
    }
    for(unsigned i=0;i<c->ple_count;++i)for(unsigned j=0;j<2;++j)state.ple[i].tail[j]=S(state.layout.tail[i][j]);
#undef S
}
static void init_state_options(const lie_qwen_mlx_config *c,unsigned rows,unsigned bits,unsigned capacity,unsigned max_rows) { init_state_reserved(c,rows,bits,capacity,max_rows,0); }
static void cache_loans(uint32_t capacity) {
    actual_capacity=capacity;
    lie_cuda_attn_prep_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=state.status.rows,.capacity=capacity,.context=capacity,.bits=state.options.kv_bits,.epsilon=(float)state.config.rms_epsilon};
    lie_cuda_qsa_score_args q={.abi_version=1,.struct_bytes=sizeof(q),.rows=state.status.rows,.capacity=capacity,.context=capacity,.budget=state.config.index_budget,.epsilon=(float)state.config.rms_epsilon};
    lie_cuda_attn_prep_sizes z;lie_cuda_qsa_score_sizes qs;
    assert(lie_cuda_attn_prep_layout(&a,&z,NULL)==LIE_OK && lie_cuda_qsa_score_layout(&q,&qs,NULL)==LIE_OK);
    for(unsigned i=0;i<state.config.layers;++i)if(state.config.layer_types[i]==LIE_QWEN_ATTENTION)
        state.layer[i]=(lie_cuda_qwen_layer_state){.k=fake(z.k),.v=fake(z.v),.k_scales=fake(z.k_scales),.v_scales=fake(z.v_scales),.index_keys=fake(z.index_keys),.pooled=fake(qs.pooled)};
}
static void init_state(const lie_qwen_mlx_config *c,unsigned rows,unsigned bits) { init_state_options(c,rows,bits,64,33); }
static lie_error error;
static void ok(lie_status s) { if(s!=LIE_OK)fprintf(stderr,"LIE: %s\n",error.message);assert(s==LIE_OK); }
static const lie_cuda_qwen_graph_options options={33,64,8,0,128u*1024u*1024u};
static lie_status run(lie_cuda_qwen_graph *g,void **host) {
    for(;;) {
        lie_cuda_qwen_graph_next n;lie_status r=lie_cuda_qwen_graph_step(g,NULL,0,&n,&error);if(r!=LIE_OK)return r;
        if(n.progress==LIE_QWEN_GRAPH_PLE) {
            unsigned before=submitted;lie_cuda_qwen_graph_next again;
            int live_before=branch_live;r=lie_cuda_qwen_graph_step(g,NULL,0,&again,&error);if(r!=LIE_OK)return r;
            assert(again.progress==n.progress && again.ple_bytes==n.ple_bytes && submitted==before && branch_live==live_before);
            assert(!*host);*host=malloc(n.ple_bytes);
            /* Release compilers may fold malloc+zero into the intentionally
             * fault-injected calloc. Retire the fixture on allocation refusal. */
            if(!*host)return LIE_RESOURCE_LIMIT;
            memset(*host,0,n.ple_bytes);
            if(check_rejection)assert(lie_cuda_qwen_graph_step(g,*host,n.ple_bytes-1,&n,&error)==LIE_INVALID);
            r=lie_cuda_qwen_graph_step(g,*host,n.ple_bytes,&n,&error);if(r!=LIE_OK)return r;
        }
        if(n.progress==LIE_QWEN_GRAPH_SEALED)return LIE_OK;
    }
}
static void cleanup(lie_cuda_qwen_graph **g,void *host) {
    fail_at=0;
    if(state.status.holds) {
        if(state.status.phase==LIE_QWEN_STATE_ACTIVE)ok(lie_cuda_qwen_graph_abort(*g,&error));
        assert(cudaStreamSynchronize(state.stream)==cudaSuccess);
        if(state.status.phase==LIE_QWEN_STATE_SEALED)state.status.phase=LIE_QWEN_STATE_READY;
        if(state.status.phase==LIE_QWEN_STATE_READY)ok(lie_cuda_qwen_graph_retire(*g,&error));
    }
    ok(lie_cuda_qwen_graph_close(g,&error));branch_live=0;branch_loan=(lie_cuda_hc_writeback_args){0};free(host);assert(!pins && !allocations && !state.status.holds && !pending.bytes && !host_pin && !table_queued);
}
static lie_cuda_memory *graph_memory(void) {
    lie_cuda_memory_options o={.abi_version=LIE_CUDA_MEMORY_ABI,.struct_bytes=sizeof(o),
        .pool={LIE_CACHE_POOL_ABI,sizeof(lie_cache_pool_options),128,128,256u*1024u*1024u},.metadata_budget_bytes=UINT64_MAX};
    uint64_t bytes;ok(lie_cuda_memory_plan(&o,&bytes,&error));o.metadata_budget_bytes=bytes;
    lie_cuda_memory *m=NULL;ok(lie_cuda_memory_create(&o,&m,&error));return m;
}
static void shared_graph_cleanup(lie_cuda_qwen_graph **g,lie_cuda_memory **m) {
    fail_at=0;
    if(state.status.holds) {
        if(state.status.phase==LIE_QWEN_STATE_ACTIVE)ok(lie_cuda_qwen_graph_abort(*g,&error));
        assert(cudaStreamSynchronize(state.stream)==cudaSuccess);
        if(state.status.phase==LIE_QWEN_STATE_SEALED)state.status.phase=LIE_QWEN_STATE_READY;
        if(state.status.phase==LIE_QWEN_STATE_READY)ok(lie_cuda_qwen_graph_retire(*g,&error));
    }
    ok(lie_cuda_qwen_graph_close(g,&error));branch_live=0;branch_loan=(lie_cuda_hc_writeback_args){0};
    lie_cuda_memory_status z;ok(lie_cuda_memory_snapshot(*m,&z,&error));
    assert(!z.pins && !z.pool.allocated_bytes && private_streams==1 && !pins && !host_pin && !table_queued && !pending.bytes);
    ok(lie_cuda_memory_close(m,&error));assert(!allocations && !private_streams);
}
int main(void) {
    qwen_model_fixture f;qwen_model_fixture_create(&f);lie_weight_index *idx=NULL;lie_qwen_model_weights *host=NULL;
    ok(lie_weight_index_open(f.directory,&idx,&error));ok(lie_qwen_model_weights_bind(idx,&f.config,&host,&error));weights(host);calls=0;
    lie_cuda_qwen_graph_sizes z;ok(lie_cuda_qwen_graph_plan(host,&options,&z,&error));assert(z.device_bytes>z.working_bytes && z.logits_bytes==33*129*2);
    for(unsigned original=0;original<2;++original)for(unsigned mode=0;mode<2;++mode) {
        lie_qwen_graph_build b={.host=host,.c=&f.config,.rows=1,.mode=mode,.capacity=options.capacity,
            .context=options.capacity,.bits=8,.original=original,.arena={.capacity=SIZE_MAX}};
        lie_cuda_attn_layer_args a;ok(lie_qwen_graph_attention(&b,1,NULL,&a,&error));
        lie_cuda_qmm_sizes q;ok(lie_cuda_qmm_plan(&a.attention.output,&q,&error));
        unsigned slices=original && !mode && q.split_k>1;
        assert(a.attention.output.output_f32==slices);
        assert(a.attention.output.output.bytes==(uint64_t)f.config.hidden*(slices?4*q.split_k:2));
        assert(a.attention.tile_rows==(original && mode?1u:0u));
        if(original && mode)assert(!a.attention.index.scores.data && !a.attention.selection.scores.data && a.attention.attention.partial_o.bytes==6144u*4u);
        assert(b.arena.used<=z.working_bytes);
        lie_cuda_hc_writeback_args w[3];lie_cuda_attn_layer_writebacks(&a,w);
        assert(w[1].mode==(slices?3u:1u) && w[1].parts==(slices?q.split_k:0));
    }
    lie_cuda_qwen_graph_options limit=options;lie_cuda_qwen_graph_sizes bounded=z;
    limit.logits_rows=34;assert(lie_cuda_qwen_graph_plan(host,&limit,&bounded,&error)==LIE_INVALID && !memcmp(&z,&bounded,sizeof(z)));
    limit.logits_rows=33;ok(lie_cuda_qwen_graph_plan(host,&limit,&bounded,&error));assert(!memcmp(&z,&bounded,sizeof(z)));
    for(unsigned n=1;n<=17;n+=16) {
        limit.logits_rows=n;ok(lie_cuda_qwen_graph_plan(host,&limit,&bounded,&error));
        assert(bounded.logits_bytes==(uint64_t)n*129*2 && bounded.residual_bytes==z.residual_bytes && bounded.working_bytes<=z.working_bytes);
        assert(z.device_bytes-bounded.device_bytes>=z.logits_bytes-bounded.logits_bytes);
    }
    lie_cuda_qwen_graph_options small=options;small.device_budget_bytes=z.device_bytes-1;lie_cuda_qwen_graph *g=NULL;
    assert(lie_cuda_qwen_graph_create(store,&small,&g,&error)==LIE_RESOURCE_LIMIT && !g && !calls);
    /* Finish-copy contract rejects partial overlaps and short/wrapping loans
     * before a device launch; exact self-copy is the one allowed alias. */
    lie_cuda_span source=fake(128),target=fake(128),guard=fake(4);
    ok(lie_qwen_graph_copy_validate(source,target,128,guard,(void*)1,&error));
    ok(lie_qwen_graph_copy_validate(source,source,128,guard,(void*)1,&error));
    lie_cuda_span partial={(char*)source.data+16,128},short_loan=target;--short_loan.bytes;
    assert(lie_qwen_graph_copy_validate(source,partial,128,guard,(void*)1,&error)==LIE_INVALID);
    assert(lie_qwen_graph_copy_validate(source,short_loan,128,guard,(void*)1,&error)==LIE_INVALID);
    assert(lie_qwen_graph_copy_validate(source,target,127,guard,(void*)1,&error)==LIE_INVALID);
    assert(lie_qwen_graph_copy_validate(source,target,128,source,(void*)1,&error)==LIE_INVALID);
    assert(lie_qwen_graph_copy_validate(source,target,128,(lie_cuda_span){0},(void*)1,&error)==LIE_INVALID);
    assert(lie_qwen_graph_copy_validate(source,target,128,guard,NULL,&error)==LIE_INVALID);
    lie_cuda_span wrapping={(void*)(UINTPTR_MAX-1),128};
    assert(lie_qwen_graph_copy_validate(wrapping,target,128,guard,(void*)1,&error)==LIE_INVALID);
    unsigned cases=0,refusals=0;const unsigned capacities[]={0,1,17};
    for(unsigned cap=0;cap<3;++cap)for(unsigned mode=0;mode<2;++mode)for(unsigned bits=0;bits<=8;bits+=8)for(unsigned last=0;last<(mode?3u:2u);++last)for(unsigned rows=1;rows<=33;rows+=16) {
        lie_cuda_qwen_graph_options o=options;o.kv_bits=bits;o.logits_rows=capacities[cap];ok(lie_cuda_qwen_graph_create(store,&o,&g,&error));init_state(&f.config,rows,bits);
        lie_cuda_qwen_graph_hc_status hc_status;ok(lie_cuda_qwen_graph_hc_snapshot(g,&hc_status,&error));
        assert(!hc_status.upmix.passed && !hc_status.upmix.checked && !hc_status.upmix.cached && !hc_status.upmix.mismatch && !hc_status.upmix.backend_failed && !hc_status.upmix_submissions);
        if(o.logits_rows && rows>o.logits_rows && last==LIE_QWEN_HEAD_ALL) {
            unsigned before=submitted;assert(lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,1},mode,last,&error)==LIE_INVALID);
            assert(!state.status.holds && state.status.phase==LIE_QWEN_STATE_ACTIVE && submitted==before);cleanup(&g,NULL);++refusals;continue;
        }
        lie_cuda_qwen_state_ticket t={&state,1};if(last==LIE_QWEN_HEAD_NONE)assert(lie_cuda_qwen_graph_begin(g,&state,t,0,last,&error)==LIE_INVALID && !state.status.holds);ok(lie_cuda_qwen_graph_begin(g,&state,t,mode,last,&error));assert(lie_cuda_qwen_graph_close(&g,&error)==LIE_INVALID);
        unsigned heads_before=heads,readouts_before=readouts,flushes_before=boundary_flushes,copies_before=finish_copies;void *input=NULL;ok(run(g,&input));assert(heads-heads_before==(last==LIE_QWEN_HEAD_NONE?0:1));assert(readouts-readouts_before==(last==LIE_QWEN_HEAD_NONE?1:0) && boundary_flushes-flushes_before==1 && !branch_live);assert(finish_copies-copies_before==1u+((last==LIE_QWEN_HEAD_LAST || last==LIE_QWEN_HEAD_NONE) && rows>1));assert(state.status.phase==LIE_QWEN_STATE_SEALED && state.status.holds==1);
        lie_cuda_span logits;uint32_t output_rows;assert(lie_cuda_qwen_graph_logits(g,&logits,&output_rows,&error)==LIE_INVALID);
        assert(cudaStreamSynchronize(state.stream)==cudaSuccess);state.status.phase=LIE_QWEN_STATE_READY;
        if(last==LIE_QWEN_HEAD_NONE) { logits=(lie_cuda_span){(void*)1,7};output_rows=99;assert(lie_cuda_qwen_graph_logits(g,&logits,&output_rows,&error)==LIE_INVALID && logits.data==(void*)1 && logits.bytes==7 && output_rows==99); }
        else { ok(lie_cuda_qwen_graph_logits(g,&logits,&output_rows,&error));assert(output_rows==(last?1:rows) && logits.bytes==(uint64_t)output_rows*129*2); }
        ok(lie_cuda_qwen_graph_retire(g,&error));cleanup(&g,input);++cases;
    }
    check_rejection=0;calls=0;submitted=0;init_state(&f.config,3,8);ok(lie_cuda_qwen_graph_create(store,&options,&g,&error));ok(lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,1},0,0,&error));void *input=NULL;ok(run(g,&input));unsigned count=calls;
    cleanup(&g,input);unsigned tested=0;
    for(unsigned at=1;at<=count;++at) {
        calls=0;submitted=0;fail_at=at;init_state(&f.config,3,8);g=NULL;input=NULL;
        lie_status r=lie_cuda_qwen_graph_create(store,&options,&g,&error);
        if(r==LIE_OK)r=lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,1},0,0,&error);
        if(r==LIE_OK)r=run(g,&input);
        assert(r!=LIE_OK);cleanup(&g,input);++tested;
    }
    /* Failed release/free/unpin retains ownership for a second retirement. */
    for(unsigned target=1;target<=3;++target) {
        calls=0;init_state(&f.config,3,8);ok(lie_cuda_qwen_graph_create(store,&options,&g,&error));ok(lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,1},0,0,&error));input=NULL;ok(run(g,&input));assert(cudaStreamSynchronize(state.stream)==cudaSuccess);state.status.phase=LIE_QWEN_STATE_READY;
        if(target==1) { fail_at=calls+2;assert(lie_cuda_qwen_graph_retire(g,&error)==LIE_BACKEND_FAILED); }
        else { ok(lie_cuda_qwen_graph_retire(g,&error));fail_at=calls+target;assert(lie_cuda_qwen_graph_close(&g,&error)==LIE_BACKEND_FAILED && g); }
        cleanup(&g,input);++tested;
    }
    /* Adjacent GDN -> attention consumes a live branch in HC1, without PLE.
     * Cancellation while a real PLE request is pending retains arena/pin/hold
     * until the explicit completion/retirement path discards the branch. */
    flow_config=f.config;flow_config.ple_count=0;flow_config_fixture=1;calls=fail_at=0;
    init_state(&flow_config,17,8);ok(lie_cuda_qwen_graph_create(store,&options,&g,&error));
    ok(lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,1},1,LIE_QWEN_HEAD_NONE,&error));
    input=NULL;unsigned flushes_before=boundary_flushes;ok(run(g,&input));assert(!input && !branch_live && boundary_flushes==flushes_before+1);cleanup(&g,NULL);
    flow_config=f.config;flow_config.ple_layers[0]=1;calls=fail_at=0;
    init_state(&flow_config,17,8);ok(lie_cuda_qwen_graph_create(store,&options,&g,&error));
    ok(lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,1},1,LIE_QWEN_HEAD_NONE,&error));
    input=NULL;flushes_before=boundary_flushes;ok(run(g,&input));assert(input && !branch_live && boundary_flushes==flushes_before+2);cleanup(&g,input);
    calls=fail_at=0;init_state(&flow_config,3,8);ok(lie_cuda_qwen_graph_create(store,&options,&g,&error));
    ok(lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,1},1,LIE_QWEN_HEAD_NONE,&error));
    lie_cuda_qwen_graph_next next;do { ok(lie_cuda_qwen_graph_step(g,NULL,0,&next,&error)); } while(next.progress==LIE_QWEN_GRAPH_MORE);
    assert(next.progress==LIE_QWEN_GRAPH_PLE && branch_live && !pending.bytes);
    unsigned held_submissions=submitted;ok(lie_cuda_qwen_graph_abort(g,&error));assert(branch_live && submitted==held_submissions && pins==1 && allocations==1 && state.status.holds==1);
    cleanup(&g,NULL);assert(!branch_live);flow_config_fixture=0;
    /* Original multi graph/table ownership only. Two attention layers use
     * the existing real contracts and fake weight/state spans. There is no
     * numerical CPU/GPU forward and no simulated GDN arithmetic. */
    flow_config=f.config;flow_config.ple_count=0;flow_config.layer_types[0]=LIE_QWEN_ATTENTION;
    flow_config_fixture=multi_fixture=1;unsigned multi_cases=0,multi_faults=0,prefill_cases=0;
    const unsigned mr[]={1,33,257,513};lie_cuda_qwen_graph_options mo={513,8192,8,1,256u*1024u*1024u};
    const unsigned physical_limits[]={8192,262144,1048576},reserves[]={0,7,16};
    for(unsigned ci=0;ci<3;++ci)for(unsigned si=0;si<3;++si)for(unsigned bits=0;bits<=8;bits+=8)for(unsigned mode=0;mode<2;++mode)for(unsigned ri=0;ri<4;++ri) {
        unsigned reserve=reserves[si];mo.capacity=physical_limits[ci];mo.kv_bits=bits;lie_cuda_qwen_graph_multi_sizes mz;ok(lie_cuda_qwen_graph_multi_plan_reserved(host,&mo,reserve,&mz,&error));
        lie_cuda_qwen_graph_sizes old;ok(lie_cuda_qwen_graph_plan(host,&mo,&old,&error));
        assert(mz.graph.working_bytes>=old.working_bytes && mz.graph.device_bytes>old.device_bytes && mz.pinned_bytes==4208);
        lie_cuda_qwen_graph_multi_sizes saved=mz;mo.device_budget_bytes=mz.graph.device_bytes;lie_cuda_qwen_graph_options invalid=mo;invalid.max_rows=0;
        assert(lie_cuda_qwen_graph_multi_plan_reserved(host,&invalid,reserve,&mz,&error)==LIE_INVALID && !memcmp(&saved,&mz,sizeof(mz)));
        for(unsigned budget=0;budget<2;++budget) {
            lie_cuda_qwen_graph_options low=mo;uint64_t pin=saved.pinned_bytes;if(budget)--pin;else low.device_budget_bytes=saved.graph.device_bytes-1;
            unsigned before=calls;
            assert(lie_cuda_qwen_graph_multi_create_reserved(store,&low,reserve,pin,&g,&error)==LIE_RESOURCE_LIMIT && !g && calls==before);
        }
        ok(lie_cuda_qwen_graph_multi_create_reserved(store,&mo,reserve,saved.pinned_bytes,&g,&error));
        init_state_reserved(&flow_config,mr[ri],bits,mo.capacity,mo.max_rows,reserve);
        /* Equal logical geometry with a different physical cache must refuse
         * before holds/table mutation; padding is never a valid token window. */
        uint32_t physical=state.layout.cache_capacity;state.layout.cache_capacity=physical+1;
        assert(lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,1},mode,LIE_QWEN_HEAD_LAST,&error)==LIE_INVALID && !state.status.holds);
        state.layout.cache_capacity=physical;state.status.position=mo.capacity;
        assert(lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,1},mode,LIE_QWEN_HEAD_LAST,&error)==LIE_INVALID && !state.status.holds);
        state.status.position=mo.capacity-state.status.rows;
        unsigned sync_before=sync_calls,uploads_before=table_uploads,layers_before=multi_layers,prefill_before=prefill_layers,completions_before=table_completions;
        ok(lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,1},mode,LIE_QWEN_HEAD_LAST,&error));
        assert(!table_queued && sync_calls==sync_before && allocations==2 && state.status.holds==1);
        unsigned char pin_before[8192];assert(host_pin_bytes<=sizeof(pin_before));memcpy(pin_before,host_pin,host_pin_bytes);
        assert(lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,1},mode,LIE_QWEN_HEAD_LAST,&error)==LIE_INVALID);
        assert(!memcmp(pin_before,host_pin,host_pin_bytes));
        input=NULL;ok(run(g,&input));assert(!input && sync_calls==sync_before && allocations==2 && table_completions==completions_before);
        assert(table_uploads-uploads_before==(mode?0u:2u) && multi_layers-layers_before==(mode?0u:2u));
        assert(prefill_layers-prefill_before==(mode?2u:0u));
        assert(!memcmp(pin_before,host_pin,host_pin_bytes));
        assert(lie_cuda_qwen_graph_retire(g,&error)==LIE_INVALID && state.status.holds==1);
        assert(cudaStreamSynchronize(state.stream)==cudaSuccess);state.status.phase=LIE_QWEN_STATE_READY;
        assert(table_completions-completions_before==(mode?0u:2u));
        if(!mode)for(unsigned i=0;i<2;++i)assert(!memcmp(table_copy[i].dst,table_copy[i].saved,table_copy[i].bytes));
        ok(lie_cuda_qwen_graph_retire(g,&error));
        /* Fresh current cache loans after a completed cohort, including moved
         * storage and a different row layout. No graph recreation is needed. */
        if(!mode) {
            state.layer[1].k=fake(state.layer[1].k.bytes);state.status.position=7;state.status.rows=3;
            state.status.phase=LIE_QWEN_STATE_ACTIVE;++state.status.generation;
            ok(lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,2},0,LIE_QWEN_HEAD_LAST,&error));
            sync_before=sync_calls;uploads_before=table_uploads;ok(run(g,&input));
            assert(sync_calls==sync_before && table_uploads==uploads_before+2);
            assert(((const uint64_t*)table_copy[1].src)[6]==(uintptr_t)state.layer[1].k.data);
        }
        cleanup(&g,input);++multi_cases;if(mode)++prefill_cases;
    }
    /* Short original prompts still use the scalar storage entry, including
     * compact NCH and no score allocation below the fixed QSA threshold. */
    const unsigned short_rows[]={1,17,33};
    lie_cuda_qwen_graph_options short_options={33,128,8,1,256u*1024u*1024u};
    for(unsigned bits=0;bits<=8;bits+=8)for(unsigned ri=0;ri<3;++ri) {
        short_options.kv_bits=bits;lie_cuda_qwen_graph_multi_sizes short_sizes;
        ok(lie_cuda_qwen_graph_multi_plan_reserved(host,&short_options,7,&short_sizes,&error));
        ok(lie_cuda_qwen_graph_multi_create_reserved(store,&short_options,7,short_sizes.pinned_bytes,&g,&error));
        init_state_reserved(&flow_config,short_rows[ri],bits,128,33,7);state.status.position=128-short_rows[ri];
        unsigned prefill_before=prefill_layers,uploads_before=table_uploads,sync_before=sync_calls;
        ok(lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,1},1,LIE_QWEN_HEAD_LAST,&error));
        input=NULL;ok(run(g,&input));
        assert(!input && prefill_layers==prefill_before+2 && table_uploads==uploads_before && sync_calls==sync_before);
        cleanup(&g,NULL);++prefill_cases;
    }
    mo.capacity=8192;mo.device_budget_bytes=256u*1024u*1024u;mo.kv_bits=8;lie_cuda_qwen_graph_multi_sizes mz;ok(lie_cuda_qwen_graph_multi_plan(host,&mo,&mz,&error));
    calls=fail_at=0;init_state_options(&flow_config,3,8,mo.capacity,mo.max_rows);
    ok(lie_cuda_qwen_graph_multi_create(store,&mo,mz.pinned_bytes,&g,&error));
    unsigned char intact[8192];memcpy(intact,host_pin,host_pin_bytes);unsigned before=submitted;
    --state.layer[1].k.bytes;
    assert(lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,1},0,LIE_QWEN_HEAD_LAST,&error)==LIE_INVALID);
    assert(!state.status.holds && submitted==before && !table_queued && !memcmp(intact,host_pin,host_pin_bytes));++state.layer[1].k.bytes;
    ok(lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,1},0,LIE_QWEN_HEAD_LAST,&error));
    ++state.status.position;assert(lie_cuda_qwen_graph_step(g,NULL,0,&next,&error)==LIE_INVALID && !table_queued && submitted==before);--state.status.position;
    ok(lie_cuda_qwen_graph_abort(g,&error));cleanup(&g,NULL);
    /* Actual asynchronous upload prefix remains borrowed after copy2 fails.
     * A failed stream drain must retain the pin, arena, weight pin and hold. */
    calls=fail_at=0;init_state_options(&flow_config,3,8,mo.capacity,mo.max_rows);
    ok(lie_cuda_qwen_graph_multi_create(store,&mo,mz.pinned_bytes,&g,&error));
    ok(lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,1},0,LIE_QWEN_HEAD_LAST,&error));
    fail_at=calls+3;assert(lie_cuda_qwen_graph_step(g,NULL,0,&next,&error)==LIE_BACKEND_FAILED && table_queued==1);
    assert(g && host_pin && allocations==2 && pins==1 && state.status.holds==1);
    fail_at=0;assert(lie_cuda_qwen_graph_close(&g,&error)==LIE_INVALID && table_queued==1);
    state.status.phase=LIE_QWEN_STATE_FAILED;fail_at=calls+2;
    assert(lie_cuda_qwen_graph_close(&g,&error)==LIE_BACKEND_FAILED && g && table_queued==1 && host_pin && state.status.holds==1);
    cleanup(&g,NULL);++multi_faults;
    /* Isolated all-failure-boundary sweep covers resource acquisition, hold,
     * both async copies, consumer enqueue and seal. No wait/alloc is added to
     * begin/step; only explicit final fixture completion drains fake copies. */
    calls=fail_at=0;init_state_options(&flow_config,3,8,mo.capacity,mo.max_rows);
    ok(lie_cuda_qwen_graph_multi_create(store,&mo,mz.pinned_bytes,&g,&error));
    ok(lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,1},0,LIE_QWEN_HEAD_LAST,&error));input=NULL;ok(run(g,&input));unsigned multi_boundaries=calls;
    cleanup(&g,input);
    for(unsigned at=1;at<=multi_boundaries;++at) {
        calls=0;fail_at=at;init_state_options(&flow_config,3,8,mo.capacity,mo.max_rows);g=NULL;input=NULL;
        lie_status result=lie_cuda_qwen_graph_multi_create(store,&mo,mz.pinned_bytes,&g,&error);
        if(result==LIE_OK)result=lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,1},0,LIE_QWEN_HEAD_LAST,&error);
        if(result==LIE_OK)result=run(g,&input);
        assert(result!=LIE_OK);cleanup(&g,input);++multi_faults;
    }
    /* Selected original prefill uses the new layer and distinct pending HOST
     * output; every acquisition/consumer/seal failure retains owned resources
     * until the explicit completion/retirement path. No table copy is added. */
    calls=fail_at=0;init_state_options(&flow_config,33,8,mo.capacity,mo.max_rows);
    ok(lie_cuda_qwen_graph_multi_create(store,&mo,mz.pinned_bytes,&g,&error));
    ok(lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,1},1,LIE_QWEN_HEAD_LAST,&error));
    input=NULL;ok(run(g,&input));unsigned prefill_boundaries=calls;cleanup(&g,input);
    for(unsigned at=1;at<=prefill_boundaries;++at) {
        calls=0;fail_at=at;init_state_options(&flow_config,33,8,mo.capacity,mo.max_rows);g=NULL;input=NULL;
        lie_status result=lie_cuda_qwen_graph_multi_create(store,&mo,mz.pinned_bytes,&g,&error);
        if(result==LIE_OK)result=lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,1},1,LIE_QWEN_HEAD_LAST,&error);
        if(result==LIE_OK)result=run(g,&input);
        assert(result!=LIE_OK);cleanup(&g,input);
    }
    assert(prefill_cases==78);
    printf("Original prefill graph selection: %u BF16/KV8 geometry cases; %u failure boundaries PASS (HOST STUB ONLY)\n",prefill_cases,prefill_boundaries);
    calls=fail_at=0;init_state_options(&flow_config,3,8,mo.capacity,mo.max_rows);
    ok(lie_cuda_qwen_graph_multi_create(store,&mo,mz.pinned_bytes,&g,&error));fail_at=calls+2;
    assert(lie_cuda_qwen_graph_close(&g,&error)==LIE_BACKEND_FAILED && g && host_pin && allocations==2 && pins==1);
    cleanup(&g,NULL);++multi_faults;multi_fixture=multi_decode=flow_config_fixture=0;
    printf("Multi graph tables: %u BF16/KV8 PP/decode cases, current/moved cache loans, exact queued prefixes, no step wait/allocation, %u failure boundaries: PASS (CPU STUB ONLY)\n",multi_cases,multi_faults);
    /* Dynamic current loans remain distinct from fixed score/workspace limits.
     * Rebind three extents on one graph, with the capacity in the first of
     * exactly two immutable uploads. These are metadata/lifetime fixtures. */
    flow_config_fixture=multi_fixture=storage_fixture=1;
    unsigned storage_cases=0,storage_faults=0;
    const unsigned dynamic_rows[]={1,17,33};
    mo.max_rows=33;
    for(unsigned ci=0;ci<3;++ci)for(unsigned bits=0;bits<=8;bits+=8)for(unsigned mode=0;mode<2;++mode) {
        mo.capacity=physical_limits[ci];mo.kv_bits=bits;
        ok(lie_cuda_qwen_graph_multi_storage_plan_reserved(host,&mo,7,&mz,&error));mo.device_budget_bytes=mz.graph.device_bytes;
        ok(lie_cuda_qwen_graph_multi_storage_create_reserved(store,&mo,7,mz.pinned_bytes,&g,&error));
        init_state_reserved(&flow_config,1,bits,mo.capacity,mo.max_rows,7);
        const unsigned extents[]={256,ci?139264:8192,mo.capacity+7};
        for(unsigned step=0;step<3;++step) {
            state.status.rows=dynamic_rows[step];state.status.phase=LIE_QWEN_STATE_ACTIVE;state.status.generation=step+1;
            cache_loans(extents[step]);state.status.position=(actual_capacity<mo.capacity?actual_capacity:mo.capacity)-state.status.rows;
            unsigned uploads_before=table_uploads,sync_before=sync_calls,completions_before=table_completions;
            unsigned char intact_pin[8192];assert(host_pin_bytes<=sizeof(intact_pin));memcpy(intact_pin,host_pin,host_pin_bytes);
            ++state.layout.cache_capacity;
            assert(lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,step+1},mode,LIE_QWEN_HEAD_LAST,&error)==LIE_INVALID);
            --state.layout.cache_capacity;assert(!state.status.holds && !table_queued && !memcmp(intact_pin,host_pin,host_pin_bytes));
            /* A logical window cannot use a cache row not yet allocated. */
            uint32_t position=state.status.position;state.status.position=actual_capacity;
            assert(lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,step+1},mode,LIE_QWEN_HEAD_LAST,&error)==LIE_INVALID);
            state.status.position=position;
            ok(lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,step+1},mode,LIE_QWEN_HEAD_LAST,&error));
            memcpy(intact_pin,host_pin,host_pin_bytes);input=NULL;ok(run(g,&input));
            assert(!input && table_uploads==uploads_before+(mode?0:2) && sync_calls==sync_before && table_completions==completions_before);
            assert(!memcmp(intact_pin,host_pin,host_pin_bytes));
            if(!mode)assert(table_copy[0].bytes==(uint64_t)(2*state.status.rows+2)*4+4 && table_copy[1].bytes==12*8);
            assert(cudaStreamSynchronize(state.stream)==cudaSuccess);state.status.phase=LIE_QWEN_STATE_READY;
            if(!mode)for(unsigned i=0;i<2;++i)assert(!memcmp(table_copy[i].dst,table_copy[i].saved,table_copy[i].bytes));
            ok(lie_cuda_qwen_graph_retire(g,&error));++storage_cases;
        }
        cleanup(&g,NULL);
    }
    mo.capacity=8192;mo.kv_bits=8;
    ok(lie_cuda_qwen_graph_multi_storage_plan_reserved(host,&mo,7,&mz,&error));mo.device_budget_bytes=mz.graph.device_bytes;
    for(unsigned mode=0;mode<2;++mode) {
        calls=fail_at=0;init_state_reserved(&flow_config,17,8,mo.capacity,mo.max_rows,7);cache_loans(256);
        ok(lie_cuda_qwen_graph_multi_storage_create_reserved(store,&mo,7,mz.pinned_bytes,&g,&error));
        ok(lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,1},mode,LIE_QWEN_HEAD_LAST,&error));
        input=NULL;ok(run(g,&input));unsigned boundaries=calls;cleanup(&g,NULL);
        for(unsigned at=1;at<=boundaries;++at) {
            calls=0;fail_at=at;init_state_reserved(&flow_config,17,8,mo.capacity,mo.max_rows,7);cache_loans(256);g=NULL;input=NULL;
            lie_status result=lie_cuda_qwen_graph_multi_storage_create_reserved(store,&mo,7,mz.pinned_bytes,&g,&error);
            if(result==LIE_OK)result=lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,1},mode,LIE_QWEN_HEAD_LAST,&error);
            if(result==LIE_OK)result=run(g,&input);
            assert(result!=LIE_OK);cleanup(&g,input);++storage_faults;
        }
    }
    storage_fixture=multi_fixture=multi_decode=flow_config_fixture=0;
    printf("Dynamic storage graph: %u BF16/KV8 PP/decode extent cases, %u failure boundaries, exact capacity/table uploads: PASS (HOST STUB ONLY)\n",storage_cases,storage_faults);
    /* Real graph owner on the global allocator. The numerical enqueue calls
     * retain their separate validation fixtures; no model is evaluated. */
    shared_fixture=flow_config_fixture=multi_fixture=storage_fixture=1;
    unsigned shared_cases=0,shared_faults=0;
    for(unsigned bits=0;bits<=8;bits+=8)for(unsigned mode=0;mode<2;++mode) {
        calls=fail_at=0;lie_cuda_memory *memory=graph_memory();mo.kv_bits=bits;
        ok(lie_cuda_qwen_graph_multi_storage_plan_reserved(host,&mo,7,&mz,&error));mo.device_budget_bytes=mz.graph.device_bytes;
        init_state_reserved(&flow_config,17,bits,mo.capacity,mo.max_rows,7);cache_loans(256);
        ok(lie_cuda_qwen_graph_multi_storage_create_shared_reserved(store,&mo,7,mz.pinned_bytes,memory,&g,&error));
        lie_cuda_memory_status memory_status;ok(lie_cuda_memory_snapshot(memory,&memory_status,&error));
        assert(private_streams==1 && memory_status.pins==1);
        unsigned uploads_before=table_uploads;
        assert(lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,1},mode,LIE_QWEN_HEAD_LAST,&error)==LIE_INVALID);
        assert(!state.status.holds && table_uploads==uploads_before);state.stream=private_stream;
        unsigned sync_before=sync_calls;
        ok(lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,1},mode,LIE_QWEN_HEAD_LAST,&error));input=NULL;ok(run(g,&input));
        assert(!input && sync_calls==sync_before && table_uploads==uploads_before+(mode?0:2));
        shared_graph_cleanup(&g,&memory);++shared_cases;
    }
    for(unsigned mode=0;mode<2;++mode) {
        calls=fail_at=0;lie_cuda_memory *memory=graph_memory();mo.kv_bits=8;
        ok(lie_cuda_qwen_graph_multi_storage_plan_reserved(host,&mo,7,&mz,&error));mo.device_budget_bytes=mz.graph.device_bytes;
        init_state_reserved(&flow_config,17,8,mo.capacity,mo.max_rows,7);cache_loans(256);state.stream=private_stream;
        unsigned before=calls;
        ok(lie_cuda_qwen_graph_multi_storage_create_shared_reserved(store,&mo,7,mz.pinned_bytes,memory,&g,&error));
        ok(lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,1},mode,LIE_QWEN_HEAD_LAST,&error));input=NULL;ok(run(g,&input));
        unsigned boundaries=calls-before;shared_graph_cleanup(&g,&memory);
        for(unsigned at=1;at<=boundaries;++at) {
            calls=fail_at=0;memory=graph_memory();init_state_reserved(&flow_config,17,8,mo.capacity,mo.max_rows,7);cache_loans(256);state.stream=private_stream;input=NULL;
            fail_at=calls+at;
            lie_status result=lie_cuda_qwen_graph_multi_storage_create_shared_reserved(store,&mo,7,mz.pinned_bytes,memory,&g,&error);
            if(result==LIE_OK)result=lie_cuda_qwen_graph_begin(g,&state,(lie_cuda_qwen_state_ticket){&state,1},mode,LIE_QWEN_HEAD_LAST,&error);
            if(result==LIE_OK)result=run(g,&input);
            assert(result!=LIE_OK && !input);shared_graph_cleanup(&g,&memory);++shared_faults;
        }
    }
    shared_fixture=flow_config_fixture=multi_fixture=storage_fixture=multi_decode=0;
    printf("Shared graph owner: %u BF16/KV8 PP/decode cases, wrong-queue refusal before hold/upload, %u failure boundaries PASS (HOST STUB ONLY)\n",shared_cases,shared_faults);
    /* New startup stream lifetime: no inference stage/transaction runs here. */
    preparation_config=f.config;preparation_config.hidden=2560;preparation_config.hc_streams=4;preparation_config.hc_lowrank=320;
    preparation_fixture=1;lie_cuda_qwen_graph_options po={512,1024,8,1,128u*1024u*1024u};calls=0;prepare_calls=0;
    ok(lie_cuda_qwen_graph_create(store,&po,&g,&error));unsigned preparation_boundaries=calls;
    assert(prepare_calls==2 && pins==1 && allocations==1 && !private_streams);
    lie_cuda_qwen_graph_hc_status observation;ok(lie_cuda_qwen_graph_hc_snapshot(g,&observation,&error));assert(observation.upmix.checked && observation.upmix.passed && !observation.upmix_submissions);
    lie_cuda_hc_write_norm_qualification wn;uint64_t wn_count;ok(lie_cuda_qwen_graph_write_norm_snapshot(g,&wn,&wn_count,&error));assert(wn.checked && wn.passed && !wn_count);
    cleanup(&g,NULL);
    for(unsigned at=1;at<=preparation_boundaries;++at) {
        calls=0;fail_at=at;assert(lie_cuda_qwen_graph_create(store,&po,&g,&error)!=LIE_OK);cleanup(&g,NULL);assert(!private_streams);
    }
    /* Keep a partially initialized owner with the private stream still live,
     * then fail either synchronization or destruction during close. */
    for(unsigned retirement=1;retirement<=2;++retirement) {
        calls=0;fail_at=preparation_boundaries-1;
        assert(lie_cuda_qwen_graph_create(store,&po,&g,&error)==LIE_BACKEND_FAILED && g && private_streams==1);
        fail_at=calls+1+retirement;
        assert(lie_cuda_qwen_graph_close(&g,&error)==LIE_BACKEND_FAILED && g && private_streams==1 && pins==1 && allocations==1);
        cleanup(&g,NULL);assert(!private_streams);
    }
    preparation_fixture=0;
    lie_qwen_model_weights_close(&host);lie_weight_index_close(&idx);qwen_model_fixture_close(&f);
    assert(cases==78 && refusals==12);
    printf("Graph contracts: %u PP/TG, BF16/int8, bounded full/last/no-head cases; %u logits-capacity refusals; %u failure boundaries: PASS (CPU STUB ONLY)\n",cases,refusals,tested);
    printf("HC startup private-stream ownership: %u initialization plus 2 retirement fault boundaries: PASS (CPU STUB ONLY)\n",preparation_boundaries);return 0;
}
