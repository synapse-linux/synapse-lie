/* SPDX-License-Identifier: MIT */
/* Session ownership and byte candidates only, never numerical inference. */
#include "lie/cuda_qwen_state.h"
#include "lie/cuda_qwen_cycle.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#ifdef LIE_STATE_STUB
enum { GET,STREAM,EVENT,ALLOC,PIN,ZERO,COPY,RECORD,QUERY,DRAIN,FREE,UNPIN,UNEVENT,UNSTREAM,HEAP,NCALLS };
static unsigned calls[NCALLS],failures[NCALLS],allocations,streams,events;static int device;
typedef struct { void *dst;const void *src;size_t n;int value; } op;
struct test_stream { op ops[2048];unsigned issued,completed; };
struct test_event { cudaStream_t stream;unsigned target; };
static cudaStream_t active;
static int dynamic_fixture;
static unsigned cache_oom,oom_clears;static cudaError_t last_error;
static enum cudaStreamCaptureMode capture_mode=cudaStreamCaptureModeRelaxed;
static int reject(unsigned kind) { return ++calls[kind]==failures[kind]; }
void *__real_calloc(size_t,size_t);
void *__wrap_calloc(size_t n,size_t m) { return reject(HEAP)?NULL:__real_calloc(n,m); }
cudaError_t cudaGetDevice(int *p) { if(reject(GET))return cudaErrorUnknown;*p=device;return cudaSuccess; }
cudaError_t cudaGetLastError(void) { cudaError_t e=last_error;last_error=cudaSuccess;++oom_clears;return e; }
const char *cudaGetErrorString(cudaError_t c) { (void)c;return "Injected runtime failure"; }
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *p,unsigned f) { assert(!active && f==cudaStreamNonBlocking);if(reject(STREAM))return cudaErrorUnknown;active=*p=__real_calloc(1,sizeof(**p));assert(*p);++streams;return cudaSuccess; }
static void complete_ops(cudaStream_t s) {
    while(s->completed<s->issued) { op *p=&s->ops[s->completed++];if(p->src)memcpy(p->dst,p->src,p->n);else memset(p->dst,p->value,p->n); }
}
cudaError_t cudaStreamSynchronize(cudaStream_t s) {
    assert(s==active);if(reject(DRAIN))return cudaErrorUnknown;complete_ops(s);
    return cudaSuccess;
}
cudaError_t cudaStreamDestroy(cudaStream_t s) { assert(s==active && s->completed==s->issued);if(reject(UNSTREAM))return cudaErrorUnknown;free(s);active=NULL;--streams;return cudaSuccess; }
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *p,unsigned f) { assert(f==cudaEventDisableTiming);if(reject(EVENT))return cudaErrorUnknown;*p=__real_calloc(1,sizeof(**p));assert(*p);++events;return cudaSuccess; }
cudaError_t cudaEventRecord(cudaEvent_t e,cudaStream_t s) { if(reject(RECORD))return cudaErrorUnknown;e->stream=s;e->target=s->issued;return cudaSuccess; }
cudaError_t cudaEventQuery(cudaEvent_t e) { if(reject(QUERY))return cudaErrorUnknown;assert(e->stream);return e->stream->completed>=e->target?cudaSuccess:cudaErrorNotReady; }
cudaError_t cudaEventSynchronize(cudaEvent_t e) { assert(e && e->stream);complete_ops(e->stream);return e->stream->completed>=e->target?cudaSuccess:cudaErrorUnknown; }
cudaError_t cudaEventDestroy(cudaEvent_t e) { if(reject(UNEVENT))return cudaErrorUnknown;free(e);--events;return cudaSuccess; }
cudaError_t cudaThreadExchangeStreamCaptureMode(enum cudaStreamCaptureMode *mode) {
    assert(mode);enum cudaStreamCaptureMode previous=capture_mode;capture_mode=*mode;*mode=previous;return cudaSuccess;
}
cudaError_t cudaMalloc(void **p,size_t n) { if(reject(ALLOC))return cudaErrorUnknown;if(cache_oom) { --cache_oom;last_error=cudaErrorMemoryAllocation;return last_error; }assert(last_error==cudaSuccess);*p=aligned_alloc(256,(n+255u)&~(size_t)255);assert(*p);memset(*p,0xa5,n);++allocations;return cudaSuccess; }
cudaError_t cudaMallocHost(void **p,size_t n) { if(reject(PIN))return cudaErrorUnknown;*p=malloc(n);assert(*p);++allocations;return cudaSuccess; }
cudaError_t cudaFree(void *p) { if(dynamic_fixture && active)complete_ops(active);assert(!active || active->issued==active->completed);if(reject(FREE))return cudaErrorUnknown;free(p);--allocations;return cudaSuccess; }
cudaError_t cudaFreeHost(void *p) { assert(!active || active->issued==active->completed);if(reject(UNPIN))return cudaErrorUnknown;free(p);--allocations;return cudaSuccess; }
cudaError_t cudaMemcpyAsync(void *d,const void *s,size_t n,int kind,cudaStream_t st) { assert(st==active && st->issued<2048 && (kind==cudaMemcpyHostToDevice || kind==cudaMemcpyDeviceToHost || (dynamic_fixture && kind==cudaMemcpyDeviceToDevice)));if(reject(COPY))return cudaErrorUnknown;st->ops[st->issued++]=(op){d,s,n,0};return cudaSuccess; }
cudaError_t cudaMemsetAsync(void *d,int value,size_t n,cudaStream_t st) { assert(st==active && st->issued<2048);if(reject(ZERO))return cudaErrorUnknown;st->ops[st->issued++]=(op){d,NULL,n,value};return cudaSuccess; }
static void reset(void) { assert(!allocations && !streams && !events && !active && !cache_oom && last_error==cudaSuccess);memset(calls,0,sizeof(calls));memset(failures,0,sizeof(failures));oom_clears=0;device=0; }
#endif
#define CUDA(x) do { cudaError_t ce=(x);if(ce!=cudaSuccess)fprintf(stderr,"CUDA: %s\n",cudaGetErrorString(ce));assert(ce==cudaSuccess); } while(0)
static lie_error error;
static void ok(lie_status s) { if(s!=LIE_OK)fprintf(stderr,"LIE: %s\n",error.message);assert(s==LIE_OK); }
static unsigned dynamic_head;
static lie_qwen_mlx_config config(void) {
    return (lie_qwen_mlx_config){.hidden=512,.layers=3,.vocab=129,.layer_types={LIE_QWEN_LINEAR,LIE_QWEN_ATTENTION,LIE_QWEN_LINEAR},
        .heads=24,.kv_heads=2,.head_dim=256,.rotary_dim=64,.key_heads=8,.value_heads=24,.key_dim=128,.value_dim=128,.conv_kernel=4,
        .hc_streams=1,.index_heads=4,.index_kv_heads=1,.index_dim=128,.index_budget=2048,.index_ratio=4,
        .ple_count=2,.ple_layers={0,2},.ple_kernel=4,.ngram_size=3,.ple_eos=99,.mtp_layers=dynamic_head};
}
static const lie_cuda_qwen_state_options options={64,33,8,0,64u*1024u*1024u,4096};
static lie_cuda_qwen_state *create(void) { lie_cuda_qwen_state *s=NULL;lie_qwen_mlx_config c=config();ok(lie_cuda_qwen_state_create(&c,&options,&s,&error));return s; }
static lie_cuda_qwen_state_status state(lie_cuda_qwen_state *s) { lie_cuda_qwen_state_status out;ok(lie_cuda_qwen_state_snapshot(s,&out,&error));return out; }
static lie_cuda_qwen_state_view view(lie_cuda_qwen_state *s) { lie_cuda_qwen_state_view out;ok(lie_cuda_qwen_state_borrow(s,&out,&error));return out; }
static void bytes(lie_cuda_qwen_state_view v,lie_cuda_span p,unsigned char value) {
    if(!p.bytes)return;
    unsigned char *host=malloc((size_t)p.bytes);assert(host);CUDA(cudaMemcpyAsync(host,p.data,(size_t)p.bytes,cudaMemcpyDeviceToHost,v.stream));CUDA(cudaStreamSynchronize(v.stream));
    for(size_t i=0;i<p.bytes;++i)assert(host[i]==value);
    free(host);
}
static void write_candidate(lie_cuda_qwen_state_view v,unsigned char value) {
    for(unsigned i=0;i<3;++i)for(unsigned j=0;j<2;++j) {
        lie_cuda_span p=j?v.layers[i].convolution[1-v.current]:v.layers[i].recurrent[1-v.current];
        if(p.bytes)CUDA(cudaMemsetAsync(p.data,value,(size_t)p.bytes,v.stream));
    }
    for(unsigned i=0;i<2;++i)CUDA(cudaMemsetAsync(v.ple[i].tail[1-v.current].data,value,(size_t)v.ple[i].tail[1-v.current].bytes,v.stream));
}
static void append_cache(lie_cuda_qwen_state_view v,unsigned position,unsigned rows,unsigned char value) {
    const lie_cuda_qwen_layer_state *l=&v.layers[1];lie_cuda_span planes[]={l->k,l->v,l->k_scales,l->v_scales,l->index_keys};
    for(unsigned i=0;i<5;++i)if(planes[i].bytes) { size_t stride=(size_t)planes[i].bytes/64;CUDA(cudaMemsetAsync((char*)planes[i].data+position*stride,value,rows*stride,v.stream)); }
    unsigned first=position/4,last=(position+rows)/4;
    if(last>first)CUDA(cudaMemsetAsync((char*)l->pooled.data+first*256,value,(last-first)*256,v.stream));
}
static void cache_prefix(lie_cuda_qwen_state_view v,unsigned rows,unsigned char value) {
    const lie_cuda_qwen_layer_state *l=&v.layers[1];lie_cuda_span planes[]={l->k,l->v,l->k_scales,l->v_scales,l->index_keys};
    for(unsigned i=0;i<5;++i)if(planes[i].bytes) { planes[i].bytes=planes[i].bytes/64*rows;bytes(v,planes[i],value); }
    if(rows/4)bytes(v,(lie_cuda_span){l->pooled.data,rows/4*256},value);
}
static void check_bank(lie_cuda_qwen_state_view v,unsigned bank,unsigned char value) {
    for(unsigned i=0;i<3;++i) { bytes(v,v.layers[i].recurrent[bank],value);bytes(v,v.layers[i].convolution[bank],value); }
    for(unsigned i=0;i<2;++i)bytes(v,v.ple[i].tail[bank],value);
}
static void complete(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,lie_cuda_qwen_state_view v) {
    uint32_t done=123;ok(lie_cuda_qwen_state_poll(s,t,&done,&error));
#ifdef LIE_STATE_STUB
    assert(!done);
#endif
    CUDA(cudaStreamSynchronize(v.stream));ok(lie_cuda_qwen_state_poll(s,t,&done,&error));assert(done && state(s).phase==LIE_QWEN_STATE_READY);
}
static void *other(void *p) { lie_cuda_qwen_state *s=p;lie_cuda_qwen_state_status out;assert(lie_cuda_qwen_state_snapshot(s,&out,NULL)==LIE_WRONG_OWNER);assert(lie_cuda_qwen_state_close(&s,NULL)==LIE_WRONG_OWNER);return NULL; }
static void lifecycle(void) {
    lie_cuda_qwen_state *s=create();lie_cuda_qwen_state_view v=view(s);check_bank(v,0,0);check_bank(v,1,0);
    assert(v.history_tokens==2 && v.history[0]==99 && v.history[1]==99 && !v.rope.bytes);
    pthread_t peer;assert(!pthread_create(&peer,NULL,other,s) && !pthread_join(peer,NULL));
    int32_t ids[]={1,99,4};lie_cuda_qwen_state_ticket t={0},old;lie_cuda_span flag={0};CUDA(cudaMalloc(&flag.data,4));flag.bytes=4;
    ok(lie_cuda_qwen_state_hold(s,&error));assert(lie_cuda_qwen_state_begin(s,ids,3,&t,&error)==LIE_INVALID && !t.owner);assert(lie_cuda_qwen_state_close(&s,&error)==LIE_INVALID);ok(lie_cuda_qwen_state_release(s,&error));
    int32_t invalid[]={-1,129};for(unsigned i=0;i<2;++i)assert(lie_cuda_qwen_state_begin(s,invalid+i,1,&t,&error)==LIE_INVALID && !t.owner);
    ok(lie_cuda_qwen_state_begin(s,ids,3,&t,&error));old=t;v=view(s);ids[0]=5;assert(v.tokens[0]==1 && v.rows==3 && state(s).position==0);
    assert(lie_cuda_qwen_state_resolve(s,t,1,&error)==LIE_INVALID && lie_cuda_qwen_state_close(&s,&error)==LIE_INVALID);
    write_candidate(v,0x31);append_cache(v,0,3,0x31);CUDA(cudaMemsetAsync(flag.data,0,4,v.stream));ok(lie_cuda_qwen_state_seal(s,t,flag,&error));
    ok(lie_cuda_qwen_state_hold(s,&error));complete(s,t,v);assert(lie_cuda_qwen_state_resolve(s,t,1,&error)==LIE_INVALID);ok(lie_cuda_qwen_state_release(s,&error));
    ok(lie_cuda_qwen_state_resolve(s,t,1,&error));v=view(s);assert(state(s).position==3 && v.current==1 && v.history[0]==99 && v.history[1]==4);check_bank(v,1,0x31);check_bank(v,0,0);
    /* Cancel after seal, and numerical failure: accepted state/history survive. */
    for(unsigned failure=0;failure<2;++failure) {
        ok(lie_cuda_qwen_state_begin(s,ids,3,&t,&error));v=view(s);assert(t.generation>old.generation);
        assert(lie_cuda_qwen_state_cancel(s,old,&error)==LIE_INVALID);write_candidate(v,0x52);append_cache(v,3,3,0x52);
        CUDA(cudaMemsetAsync(flag.data,failure?1:0,4,v.stream));ok(lie_cuda_qwen_state_seal(s,t,flag,&error));
        if(!failure)ok(lie_cuda_qwen_state_cancel(s,t,&error));
        complete(s,t,v);
        assert(lie_cuda_qwen_state_resolve(s,t,1,&error)==(failure?LIE_BACKEND_FAILED:LIE_CANCELLED));
        ok(lie_cuda_qwen_state_resolve(s,t,0,&error));v=view(s);assert(state(s).position==3 && v.current==1 && v.history[0]==99 && v.history[1]==4);check_bank(v,1,0x31);cache_prefix(v,3,0x31);
    }
    /* Empty-status abort never reads an uninitialized device status. */
    ok(lie_cuda_qwen_state_begin(s,ids,1,&t,&error));v=view(s);ok(lie_cuda_qwen_state_seal(s,t,(lie_cuda_span){0},&error));complete(s,t,v);assert(lie_cuda_qwen_state_resolve(s,t,1,&error)==LIE_CANCELLED);ok(lie_cuda_qwen_state_resolve(s,t,0,&error));
    /* Recovery advances every bank together; raw history is not EOS-normalized. */
    ok(lie_cuda_qwen_state_begin(s,ids,1,&t,&error));v=view(s);write_candidate(v,0x73);append_cache(v,3,1,0x73);CUDA(cudaMemsetAsync(flag.data,0,4,v.stream));ok(lie_cuda_qwen_state_seal(s,t,flag,&error));complete(s,t,v);ok(lie_cuda_qwen_state_resolve(s,t,1,&error));
    v=view(s);assert(state(s).position==4 && v.current==0 && v.history[0]==4 && v.history[1]==5);check_bank(v,0,0x73);
    CUDA(cudaFree(flag.data));ok(lie_cuda_qwen_state_close(&s,&error));assert(!s);
}
static void plans(void) {
    lie_qwen_mlx_config c=config();lie_cuda_qwen_state_options o=options;lie_cuda_qwen_state_sizes p;
    ok(lie_cuda_qwen_state_plan(&c,&o,&p,&error));assert(p.linear_layers==2 && p.attention_layers==1 && p.ple_layers==2 && p.pinned_bytes==140);
    assert(p.device_bytes==p.control_bytes+p.recurrent_bytes+p.cache_bytes+p.ple_bytes && p.recurrent_bytes==2*(2*24*128*128*4+2*3*40*128*2));
    for(unsigned bits=0;bits<=8;bits+=4)for(unsigned power=13;power<=20;++power) {
        c.hidden=2560;c.hc_streams=4;c.key_heads=16;c.value_heads=48;c.layers=48;c.ple_count=1;c.ple_layers[0]=1;
        for(unsigned i=0;i<48;++i)c.layer_types[i]=i%4==3?LIE_QWEN_ATTENTION:LIE_QWEN_LINEAR;
        o.capacity=1u<<power;o.kv_bits=bits;o.rope_axes=1;
        ok(lie_cuda_qwen_state_plan(&c,&o,&p,&error));assert(p.linear_layers==36 && p.attention_layers==12);
        printf("{\"scope\":\"state-accounting-only\",\"capacity\":%u,\"kv_bits\":%u,\"device_bytes\":%llu,\"cache_bytes\":%llu,\"metadata_bytes\":%llu}\n",o.capacity,bits,(unsigned long long)p.device_bytes,(unsigned long long)p.cache_bytes,(unsigned long long)p.metadata_bytes);
    }
    lie_cuda_qwen_state_sizes unchanged=p;o.capacity=1048577;assert(lie_cuda_qwen_state_plan(&c,&o,&p,&error)==LIE_INVALID && !memcmp(&p,&unchanged,sizeof(p)));
    c=config();o=options;lie_cuda_qwen_state *s=NULL;
    for(unsigned i=0;i<2;++i) { lie_cuda_qwen_state_options small=o;if(i)small.pinned_budget_bytes=1;else small.device_budget_bytes=1;assert(lie_cuda_qwen_state_create(&c,&small,&s,&error)==LIE_RESOURCE_LIMIT && !s); }
}
#ifdef LIE_STATE_STUB
extern unsigned state_cycle_numerical,state_cycle_windows,state_cycle_fail;
static void reserved_lifecycle(void) {
    const unsigned reserves[]={0,7,16};lie_qwen_mlx_config c=config();
    for(unsigned ri=0;ri<3;++ri)for(unsigned bits=0;bits<=8;bits+=4) {
        reset();lie_cuda_qwen_state_options o={17,17,bits,0,UINT64_MAX,UINT64_MAX};
        lie_cuda_qwen_state_sizes z;ok(lie_cuda_qwen_state_plan_reserved(&c,&o,reserves[ri],&z,&error));
        o.device_budget_bytes=z.device_bytes;o.pinned_budget_bytes=z.pinned_bytes;
        lie_cuda_qwen_state *s=NULL;lie_cuda_qwen_state_options low=o;--low.device_budget_bytes;
        assert(lie_cuda_qwen_state_create_reserved(&c,&low,reserves[ri],&s,&error)==LIE_RESOURCE_LIMIT && !s && !calls[GET]);
        ok(lie_cuda_qwen_state_create_reserved(&c,&o,reserves[ri],&s,&error));
        uint32_t capacity=0;ok(lie_cuda_qwen_state_cache_capacity(s,&capacity,&error));assert(capacity==17+reserves[ri]);
        const lie_qwen_mlx_config *cc;const lie_cuda_qwen_state_options *oo;
        ok(lie_cuda_qwen_state_configuration(s,&cc,&oo,&error));assert(oo->capacity==17 && cc->layers==3);
        lie_cuda_qwen_state_view v=view(s);assert(v.layers[1].k.bytes==(uint64_t)capacity*(bits==4?256:bits==8?512:1024));
        assert(v.layers[1].pooled.bytes==(uint64_t)((capacity+3)/4)*256 && v.layers[1].index_keys.bytes==(uint64_t)capacity*256);
        int32_t ids[17];for(unsigned i=0;i<17;++i)ids[i]=(int32_t)i;
        lie_cuda_qwen_state_ticket t;ok(lie_cuda_qwen_state_begin(s,ids,17,&t,&error));
        v=view(s);CUDA(cudaMemsetAsync(v.position.data,0,4,v.stream));ok(lie_cuda_qwen_state_seal(s,t,v.position,&error));complete(s,t,v);
        ok(lie_cuda_qwen_state_resolve(s,t,1,&error));assert(state(s).position==17);
        lie_cuda_qwen_state_ticket refused={0};unsigned copies=calls[COPY];
        assert(lie_cuda_qwen_state_begin(s,ids,1,&refused,&error)==LIE_INVALID && !refused.owner && copies==calls[COPY] && state(s).position==17);
        ok(lie_cuda_qwen_state_close(&s,&error));reset();
        /* The original pending-cycle constructor propagates the same extent
         * and charges it before any CUDA resource creation. */
        ok(lie_cuda_qwen_cycle_plan_reserved(&c,&o,reserves[ri],&z,&error));
        o.device_budget_bytes=z.device_bytes;o.pinned_budget_bytes=z.pinned_bytes;low=o;--low.pinned_budget_bytes;
        assert(lie_cuda_qwen_cycle_create_reserved(&c,&low,reserves[ri],&s,&error)==LIE_RESOURCE_LIMIT && !s && !calls[GET]);
        ok(lie_cuda_qwen_cycle_create_reserved(&c,&o,reserves[ri],&s,&error));
        ok(lie_cuda_qwen_state_cache_capacity(s,&capacity,&error));assert(capacity==17+reserves[ri]);
        ok(lie_cuda_qwen_state_close(&s,&error));reset();
    }
}
static unsigned original_dynamic;
static lie_cuda_qwen_state *original_create(void) {
    lie_qwen_mlx_config c=config();c.rms_epsilon=1e-5;
    lie_cuda_qwen_state_options o=options;lie_cuda_qwen_state_sizes z;
    if(original_dynamic) { o.capacity=8192;ok(lie_cuda_qwen_cycle_plan_dynamic_reserved(&c,&o,7,&z,&error)); }
    else ok(lie_cuda_qwen_cycle_plan(&c,&o,&z,&error));
    o.device_budget_bytes=z.device_bytes;o.pinned_budget_bytes=z.pinned_bytes;
    lie_cuda_qwen_state *s=NULL;ok(original_dynamic?lie_cuda_qwen_cycle_create_dynamic_reserved(&c,&o,7,&s,&error):lie_cuda_qwen_cycle_create(&c,&o,&s,&error));return s;
}
static lie_cuda_gdn_round_args original_layer(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,unsigned li) {
    uintptr_t base=UINT64_C(0x100000000)+(uint64_t)li*UINT64_C(0x100000);
    lie_cuda_gdn_cycle_weights w={{(void *)base,5120u*4u*2u},{(void *)(base+65536),24u*4u},
        {(void *)(base+65536+128),24u*4u},{(void *)(base+65536+256),128u*2u},1e-5f,LIE_GDN_TENSORFOLD};
    lie_cuda_gdn_round_args a;ok(lie_cuda_qwen_cycle_layer(s,t,li,&w,&a,&error));return a;
}
static void original_lifecycle(void) {
    reset();state_cycle_numerical=state_cycle_windows=state_cycle_fail=0;
    lie_cuda_qwen_state *s=original_create();lie_cuda_qwen_state_view v=view(s);
    int32_t ids[]={1,2,3};lie_cuda_qwen_state_ticket t;uint32_t selected;
    ok(lie_cuda_qwen_state_begin(s,ids,3,&t,&error));ok(lie_cuda_qwen_cycle_begin(s,t,1,&selected,&error));assert(selected);
    write_candidate(view(s),0x31);ok(lie_cuda_qwen_state_seal(s,t,view(s).position,&error));
    /* Numerical validation status is a separately completed zero scalar. */
    CUDA(cudaMemsetAsync(view(s).position.data,0,4,v.stream));complete(s,t,v);
    ok(lie_cuda_qwen_state_resolve(s,t,1,&error));assert(state(s).position==3 && state(s).current==1);
    lie_pending_rows_status pending;uint32_t bank;ok(lie_cuda_qwen_cycle_snapshot(s,&pending,&bank,&error));assert(bank==1 && !pending.accepted_rounds);
    if(original_dynamic) {
        lie_cuda_qwen_cache_status z;ok(lie_cuda_qwen_state_cache_snapshot(s,&z,&error));assert(z.capacity==256 && z.limit==8199 && !z.version);
        ok(lie_cuda_qwen_state_cache_ensure(s,257,&error));ok(lie_cuda_qwen_state_cache_snapshot(s,&z,&error));assert(z.capacity==8192 && z.version==1);
        ok(lie_cuda_qwen_cycle_snapshot(s,&pending,&bank,&error));assert(bank==1 && !pending.accepted_rounds && state(s).position==3 && state(s).current==1);
    }
    lie_cuda_span flag={0};CUDA(cudaMalloc(&flag.data,4));flag.bytes=4;
    for(unsigned round=0;round<3;++round) {
        unsigned before=state(s).position,cur=state(s).current;
        ok(lie_cuda_qwen_state_begin(s,ids,1,&t,&error));v=view(s);
        ok(lie_cuda_qwen_cycle_begin(s,t,0,&selected,&error));assert(selected);
        assert(lie_cuda_qwen_cycle_begin(s,t,0,&selected,&error)==LIE_INVALID);
        for(unsigned li=0;li<2;++li) {
            lie_cuda_gdn_round_args a=original_layer(s,t,li);
            assert(a.tree.pending_nodes==(round?1u:0u) && ((lie_cuda_span *)a.tree.state_loans.data)[0].data==v.layers[li?2:0].recurrent[1].data);
            ok(lie_cuda_qwen_cycle_enqueue(s,t,li,&a,(lie_cuda_span){0},&error));
        }
        CUDA(cudaMemsetAsync(flag.data,0,4,v.stream));ok(lie_cuda_qwen_state_seal(s,t,flag,&error));complete(s,t,v);
        ok(lie_cuda_qwen_state_resolve(s,t,1,&error));assert(state(s).phase==LIE_QWEN_STATE_COMMITTING && state(s).position==before && state(s).current==cur);
        assert(lie_cuda_qwen_state_resolve(s,t,0,&error)==LIE_INVALID && lie_cuda_qwen_state_close(&s,&error)==LIE_INVALID);
        uint32_t done=1;ok(lie_cuda_qwen_state_poll(s,t,&done,&error));assert(!done);
        if(round==1)ok(lie_cuda_qwen_state_cancel(s,t,&error)); /* No rollback of admitted commit. */
        CUDA(cudaStreamSynchronize(v.stream));ok(lie_cuda_qwen_state_poll(s,t,&done,&error));assert(done && state(s).phase==LIE_QWEN_STATE_IDLE && state(s).position==before+1);
        ok(lie_cuda_qwen_cycle_snapshot(s,&pending,&bank,&error));assert(bank==1 && pending.current_parity==((round+1)%2) && pending.pending_streams==1 && pending.accepted_rounds==round+1);
        assert(state(s).current==(cur^1u));
    }
    assert(state_cycle_numerical==18 && state_cycle_windows==3);
    /* Refuse a prompt pass across retained decode operands; no callback. */
    ok(lie_cuda_qwen_state_begin(s,ids,1,&t,&error));unsigned before=state_cycle_numerical;
    assert(lie_cuda_qwen_cycle_begin(s,t,1,&selected,&error)==LIE_INVALID && before==state_cycle_numerical);
    ok(lie_cuda_qwen_state_cancel(s,t,&error));ok(lie_cuda_qwen_state_seal(s,t,(lie_cuda_span){0},&error));complete(s,t,v);
    /* Aborted unattached model window never accepts or erases pending rows. */
    ok(lie_cuda_qwen_state_resolve(s,t,0,&error));
    ok(lie_cuda_qwen_cycle_snapshot(s,&pending,&bank,&error));assert(pending.pending_streams==1 && pending.accepted_rounds==3);
    uint32_t parity=pending.current_parity;uint64_t cycle_generation=pending.generation,generation=state(s).generation;
    unsigned drains=calls[DRAIN],allocs=calls[ALLOC];
    ok(lie_cuda_qwen_state_reset(s,&error));
    assert(calls[DRAIN]==drains && calls[ALLOC]==allocs && state(s).position==0 && state(s).current==0 && state(s).generation==generation);
    ok(lie_cuda_qwen_cycle_snapshot(s,&pending,&bank,&error));
    assert(!pending.pending_streams && pending.current_parity==parity && pending.generation==cycle_generation && pending.accepted_rounds==3 && !bank);
    CUDA(cudaStreamSynchronize(v.stream));check_bank(view(s),0,0);check_bank(view(s),1,0);
    assert(view(s).history[0]==99 && view(s).history[1]==99);
    /* A new request can prefill after the preceding request's decode. */
    ok(lie_cuda_qwen_state_begin(s,ids,1,&t,&error));assert(t.generation>generation);
    assert(lie_cuda_qwen_state_reset(s,&error)==LIE_INVALID);
    ok(lie_cuda_qwen_cycle_begin(s,t,1,&selected,&error));assert(selected);
    ok(lie_cuda_qwen_state_cancel(s,t,&error));ok(lie_cuda_qwen_state_seal(s,t,(lie_cuda_span){0},&error));complete(s,t,view(s));
    ok(lie_cuda_qwen_state_resolve(s,t,0,&error));
    CUDA(cudaFree(flag.data));ok(lie_cuda_qwen_state_close(&s,&error));reset();
    /* Refusal before device owner adopts the core ticket must still retire.
     * Corrupt only this fixture's HOST loan, never numerical operands. */
    s=original_create();ok(lie_cuda_qwen_state_begin(s,ids,1,&t,&error));v=view(s);
    lie_cuda_qwen_layer_state *layer=(lie_cuda_qwen_layer_state *)v.layers;
    lie_cuda_span saved=layer[0].recurrent[0];layer[0].recurrent[0]=layer[2].recurrent[0];
    before=state_cycle_numerical;
    assert(lie_cuda_qwen_cycle_begin(s,t,0,&selected,&error)==LIE_INVALID);
    assert(state(s).phase==LIE_QWEN_STATE_FAILED && state_cycle_numerical==before);
    layer[0].recurrent[0]=saved;ok(lie_cuda_qwen_state_close(&s,&error));reset();
    for(unsigned fault=1;fault<=6;++fault) {
        s=original_create();ok(lie_cuda_qwen_state_begin(s,ids,1,&t,&error));ok(lie_cuda_qwen_cycle_begin(s,t,0,&selected,&error));
        state_cycle_fail=state_cycle_numerical+fault;
        lie_status r=LIE_OK;for(unsigned li=0;li<2 && r==LIE_OK;++li){lie_cuda_gdn_round_args a=original_layer(s,t,li);r=lie_cuda_qwen_cycle_enqueue(s,t,li,&a,(lie_cuda_span){0},&error);}
        assert(r==LIE_BACKEND_FAILED && state(s).phase==LIE_QWEN_STATE_FAILED && !state(s).position);
        state_cycle_fail=0;ok(lie_cuda_qwen_state_close(&s,&error));reset();
    }
}
static unsigned faults(void) {
    reset();lie_cuda_qwen_state *s=create();unsigned counts[NCALLS];memcpy(counts,calls,sizeof(counts));ok(lie_cuda_qwen_state_close(&s,&error));reset();unsigned cases=0;
    lie_qwen_mlx_config c=config();
    failures[HEAP]=1;assert(lie_cuda_qwen_state_create(&c,&options,&s,&error)==LIE_RESOURCE_LIMIT && !s);reset();++cases;
    for(unsigned kind=GET;kind<=DRAIN;++kind)for(unsigned at=1;at<=counts[kind];++at) {
        failures[kind]=at;assert(lie_cuda_qwen_state_create(&c,&options,&s,&error)==LIE_BACKEND_FAILED);memset(failures,0,sizeof(failures));
        if(s) { assert(state(s).phase==LIE_QWEN_STATE_FAILED);ok(lie_cuda_qwen_state_close(&s,&error)); }reset();++cases;
    }
    int32_t ids[]={1,2};
    for(unsigned kind=COPY;kind<=QUERY;++kind)for(unsigned boundary=1;boundary<=(kind==COPY?3u:1u);++boundary) {
        s=create();lie_cuda_qwen_state_ticket t;failures[kind]=calls[kind]+boundary;
        lie_status r=lie_cuda_qwen_state_begin(s,ids,2,&t,&error);
        if(r==LIE_OK) { lie_cuda_qwen_state_view v=view(s);r=lie_cuda_qwen_state_seal(s,t,v.position,&error); }
        if(r==LIE_OK) { uint32_t done;r=lie_cuda_qwen_state_poll(s,t,&done,&error); }
        assert(r==LIE_BACKEND_FAILED);memset(failures,0,sizeof(failures));assert(state(s).phase==LIE_QWEN_STATE_FAILED && !state(s).position);ok(lie_cuda_qwen_state_close(&s,&error));reset();++cases;
    }
    for(unsigned kind=DRAIN;kind<=UNSTREAM;++kind) {
        s=create();failures[kind]=calls[kind]+1;assert(lie_cuda_qwen_state_close(&s,&error)==LIE_BACKEND_FAILED && s);memset(failures,0,sizeof(failures));ok(lie_cuda_qwen_state_close(&s,&error));reset();++cases;
    }
    s=create();device=1;assert(lie_cuda_qwen_state_close(&s,&error)==LIE_WRONG_OWNER && s);device=0;ok(lie_cuda_qwen_state_close(&s,&error));reset();return cases;
}
static lie_cuda_qwen_state *dynamic_create(unsigned bits) {
    lie_qwen_mlx_config c=config();lie_cuda_qwen_state_options o={8192,33,bits,0,0,4096};
    lie_cuda_qwen_state_sizes sizes;ok(lie_cuda_qwen_state_plan_dynamic_reserved(&c,&o,7,&sizes,&error));o.device_budget_bytes=sizes.device_bytes;
    lie_cuda_qwen_state *s=NULL;ok(lie_cuda_qwen_state_create_dynamic_reserved(&c,&o,7,&s,&error));return s;
}
static void dynamic_bytes(lie_cuda_qwen_state *s,unsigned keep,unsigned value) {
    lie_cuda_qwen_state_view v=view(s);lie_cuda_qwen_cache_status z;ok(lie_cuda_qwen_state_cache_snapshot(s,&z,&error));
    const lie_cuda_qwen_layer_state *l=&v.layers[1];lie_cuda_span p[]={l->k,l->v,l->k_scales,l->v_scales,l->index_keys,l->pooled};
    for(unsigned f=0;f<6;++f)if(p[f].bytes) {
        uint64_t width=f==5?256:p[f].bytes/z.capacity,prefix=(f==5?(keep+3u)/4u:keep)*width;
        unsigned char *data=malloc((size_t)p[f].bytes);assert(data);
        CUDA(cudaMemcpyAsync(data,p[f].data,(size_t)p[f].bytes,cudaMemcpyDeviceToHost,v.stream));CUDA(cudaStreamSynchronize(v.stream));
        for(uint64_t i=0;i<p[f].bytes;++i)assert(data[i]==(i<prefix?value:0));
        free(data);
    }
    lie_cuda_qwen_layer_state auxiliary={0};
    if(!dynamic_head)assert(lie_cuda_qwen_state_auxiliary_cache_borrow(s,0,&auxiliary,&error)==LIE_INVALID && !auxiliary.k.data);
    else {
        assert(lie_cuda_qwen_state_auxiliary_cache_borrow(s,1,&auxiliary,&error)==LIE_INVALID && !auxiliary.k.data);
        ok(lie_cuda_qwen_state_auxiliary_cache_borrow(s,0,&auxiliary,&error));
        assert(!auxiliary.recurrent[0].data && !auxiliary.convolution[0].data);
        lie_cuda_span extra[]={auxiliary.k,auxiliary.v,auxiliary.k_scales,auxiliary.v_scales,auxiliary.index_keys,auxiliary.pooled};
        for(unsigned f=0;f<6;++f) { assert(extra[f].bytes==p[f].bytes);bytes(v,extra[f],0); }
    }
}
static void dynamic_lifecycle(void) {
    dynamic_fixture=1;
    for(unsigned bits=0;bits<=8;bits+=4) {
        lie_cuda_qwen_state *s=dynamic_create(bits);lie_cuda_qwen_cache_status cache;
        ok(lie_cuda_qwen_state_cache_snapshot(s,&cache,&error));assert(cache.capacity==256 && cache.limit==8199 && !cache.version);
        uint64_t accounted=(uint64_t)256*(bits==4?896u:bits==8?1408u:2368u);
        assert(cache.accounted_bytes==accounted*(1u+dynamic_head) && cache.payload_bytes==(accounted+(bits?0:4))*(1u+dynamic_head) && cache.reserved_bytes>=cache.allocated_bytes && cache.allocated_bytes>=cache.payload_bytes);
        dynamic_bytes(s,0,0);
        int32_t ids[17];for(unsigned i=0;i<17;++i)ids[i]=(int32_t)i;
        lie_cuda_qwen_state_ticket ticket;ok(lie_cuda_qwen_state_begin(s,ids,17,&ticket,&error));lie_cuda_qwen_state_view v=view(s);
        const lie_cuda_qwen_layer_state *l=&v.layers[1];lie_cuda_span p[]={l->k,l->v,l->k_scales,l->v_scales,l->index_keys,l->pooled};
        for(unsigned f=0;f<6;++f)if(p[f].bytes) { size_t width=f==5?256:(size_t)p[f].bytes/256;CUDA(cudaMemsetAsync(p[f].data,0x37,(f==5?5u:17u)*width,v.stream)); }
        write_candidate(v,0x4b);lie_cuda_span flag={0};CUDA(cudaMalloc(&flag.data,4));flag.bytes=4;CUDA(cudaMemsetAsync(flag.data,0,4,v.stream));
        ok(lie_cuda_qwen_state_seal(s,ticket,flag,&error));complete(s,ticket,v);ok(lie_cuda_qwen_state_resolve(s,ticket,1,&error));
        unsigned n=calls[ALLOC],drains=calls[DRAIN];
        ok(lie_cuda_qwen_state_cache_ensure(s,256,&error));assert(calls[ALLOC]==n && calls[DRAIN]==drains);
        ok(lie_cuda_qwen_state_hold(s,&error));assert(lie_cuda_qwen_state_cache_ensure(s,257,&error)==LIE_INVALID);ok(lie_cuda_qwen_state_release(s,&error));
        if(dynamic_head) {
            lie_cuda_qwen_layer_state a;ok(lie_cuda_qwen_state_auxiliary_cache_borrow(s,0,&a,&error));
            lie_cuda_span extra[]={a.k,a.v,a.k_scales,a.v_scales,a.index_keys,a.pooled};
            /* Uncommitted auxiliary bytes must never be copied using the
             * base17-row frontier: original head length is still zero. */
            for(unsigned f=0;f<6;++f)if(extra[f].bytes)CUDA(cudaMemsetAsync(extra[f].data,0x55,(size_t)extra[f].bytes,v.stream));
        }
        ok(lie_cuda_qwen_state_cache_ensure(s,257,&error));assert(calls[DRAIN]==drains);
        ok(lie_cuda_qwen_state_cache_snapshot(s,&cache,&error));assert(cache.capacity==8192 && cache.version==1 && cache.limit==8199);
        assert(state(s).position==17 && state(s).current==1 && state(s).generation==1);dynamic_bytes(s,17,0x37);check_bank(view(s),1,0x4b);
        ok(lie_cuda_qwen_state_cache_ensure(s,8199,&error));ok(lie_cuda_qwen_state_cache_snapshot(s,&cache,&error));assert(cache.capacity==8199 && cache.version==2);
        dynamic_bytes(s,17,0x37);assert(lie_cuda_qwen_state_cache_ensure(s,8200,&error)==LIE_INVALID);
        ok(lie_cuda_qwen_state_close(&s,&error));CUDA(cudaFree(flag.data));reset();
    }
    /* A chunk cannot grow implicitly: full-request admission owns growth. */
    lie_cuda_qwen_state *s=dynamic_create(8);int32_t ids[33]={0};lie_cuda_qwen_state_ticket ticket;
    for(unsigned window=0;window<7;++window) {
        ok(lie_cuda_qwen_state_begin(s,ids,33,&ticket,&error));lie_cuda_qwen_state_view v=view(s);
        lie_cuda_span flag={0};CUDA(cudaMalloc(&flag.data,4));flag.bytes=4;CUDA(cudaMemsetAsync(flag.data,0,4,v.stream));
        ok(lie_cuda_qwen_state_seal(s,ticket,flag,&error));complete(s,ticket,v);ok(lie_cuda_qwen_state_resolve(s,ticket,1,&error));CUDA(cudaFree(flag.data));
    }
    ticket=(lie_cuda_qwen_state_ticket){0};assert(state(s).position==231);
    assert(lie_cuda_qwen_state_begin(s,ids,33,&ticket,&error)==LIE_RESOURCE_LIMIT && !ticket.generation && state(s).phase==LIE_QWEN_STATE_IDLE);
    ok(lie_cuda_qwen_state_cache_ensure(s,264,&error));ok(lie_cuda_qwen_state_begin(s,ids,33,&ticket,&error));
    ok(lie_cuda_qwen_state_seal(s,ticket,(lie_cuda_span){0},&error));complete(s,ticket,view(s));ok(lie_cuda_qwen_state_resolve(s,ticket,0,&error));
    ok(lie_cuda_qwen_state_close(&s,&error));reset();dynamic_fixture=0;
}
static void recycled_slots(void) {
    dynamic_fixture=1;
    for(unsigned bits=0;bits<=8;bits+=4) {
        lie_cuda_qwen_state *s=dynamic_create(bits);lie_cuda_qwen_cache_status z;unsigned allocs,drains;
        ok(lie_cuda_qwen_state_cache_ensure(s,257,&error));
        ok(lie_cuda_qwen_state_cache_snapshot(s,&z,&error));assert(z.capacity==8192 && z.version==1);
        lie_cuda_qwen_state_view v=view(s);unsigned char *cache_pointer=v.layers[1].k.data;
        CUDA(cudaMemsetAsync(cache_pointer,0x69,(size_t)v.layers[1].k.bytes,v.stream));
        int32_t id=7;lie_cuda_qwen_state_ticket t;
        ok(lie_cuda_qwen_state_begin(s,&id,1,&t,&error));write_candidate(view(s),0x45);
        CUDA(cudaMemsetAsync(v.position.data,0,4,v.stream));ok(lie_cuda_qwen_state_seal(s,t,v.position,&error));complete(s,t,view(s));
        ok(lie_cuda_qwen_state_resolve(s,t,1,&error));assert(state(s).position==1);
        allocs=calls[ALLOC];drains=calls[DRAIN];
        ok(lie_cuda_qwen_state_hold(s,&error));unsigned zeros=calls[ZERO];
        assert(lie_cuda_qwen_state_recycle(s,&error)==LIE_INVALID && zeros==calls[ZERO] && state(s).position==1);
        ok(lie_cuda_qwen_state_release(s,&error));
        ok(lie_cuda_qwen_state_reset(s,&error));
        assert(calls[ALLOC]==allocs && calls[DRAIN]==drains && state(s).position==0 && state(s).generation==t.generation);
        ok(lie_cuda_qwen_state_cache_snapshot(s,&z,&error));assert(z.capacity==8192 && z.version==1);
        CUDA(cudaStreamSynchronize(v.stream));assert(cache_pointer[0]==0x69);check_bank(view(s),0,0);check_bank(view(s),1,0);
        assert(view(s).history[0]==99 && view(s).history[1]==99);
        ok(lie_cuda_qwen_state_recycle(s,&error));
        ok(lie_cuda_qwen_state_cache_snapshot(s,&z,&error));assert(z.capacity==256 && z.version==2);
        dynamic_bytes(s,0,0);
        uint64_t reserved=z.reserved_bytes;allocs=calls[ALLOC];drains=calls[DRAIN];
        ok(lie_cuda_qwen_state_recycle(s,&error));
        ok(lie_cuda_qwen_state_cache_snapshot(s,&z,&error));assert(z.version==2 && z.reserved_bytes==reserved && calls[ALLOC]==allocs && calls[DRAIN]==drains);
        ok(lie_cuda_qwen_state_cache_ensure(s,257,&error));
        ok(lie_cuda_qwen_state_cache_snapshot(s,&z,&error));assert(z.capacity==8192 && z.version==3);
        ok(lie_cuda_qwen_state_begin(s,&id,1,&t,&error));assert(t.generation>1);
        assert(lie_cuda_qwen_state_recycle(s,&error)==LIE_INVALID);
        ok(lie_cuda_qwen_state_cancel(s,t,&error));ok(lie_cuda_qwen_state_seal(s,t,(lie_cuda_span){0},&error));complete(s,t,view(s));
        ok(lie_cuda_qwen_state_resolve(s,t,0,&error));ok(lie_cuda_qwen_state_recycle(s,&error));
        ok(lie_cuda_qwen_state_cache_snapshot(s,&z,&error));assert(z.capacity==256 && z.version==4);
        printf("{\"scope\":\"retired-slot-lifecycle-HOST-BYTES\",\"kv_bits\":%u,\"head\":%u,\"versions\":[0,1,2,3,4],\"reset_allocations\":0,\"reset_drains\":0,\"final_capacity\":256}\n",bits,dynamic_head);
        ok(lie_cuda_qwen_state_close(&s,&error));reset();
    }
    /* Every reset submission fault poisons the slot and can be drained/closed. */
    lie_cuda_qwen_state *s=dynamic_create(8);unsigned zeros=calls[ZERO];
    ok(lie_cuda_qwen_state_reset(s,&error));unsigned total=calls[ZERO]-zeros;
    ok(lie_cuda_qwen_state_close(&s,&error));reset();
    for(unsigned n=1;n<=total;++n) {
        s=dynamic_create(8);failures[ZERO]=calls[ZERO]+n;
        assert(lie_cuda_qwen_state_reset(s,&error)==LIE_BACKEND_FAILED && state(s).phase==LIE_QWEN_STATE_FAILED);
        memset(failures,0,sizeof(failures));assert(lie_cuda_qwen_state_recycle(s,&error)==LIE_BACKEND_FAILED);
        ok(lie_cuda_qwen_state_close(&s,&error));reset();
    }
    dynamic_fixture=0;
}
static unsigned dynamic_failures(void) {
    dynamic_fixture=1;lie_cuda_qwen_state *s=dynamic_create(8);unsigned totals[NCALLS];memcpy(totals,calls,sizeof(totals));
    ok(lie_cuda_qwen_state_close(&s,&error));reset();unsigned cases=0;
    const unsigned kinds[]={STREAM,EVENT,ALLOC,PIN,ZERO,DRAIN,HEAP};
    for(unsigned k=0;k<sizeof(kinds)/sizeof(kinds[0]);++k)for(unsigned at=1;at<=totals[kinds[k]];++at) {
        lie_qwen_mlx_config c=config();lie_cuda_qwen_state_options o={8192,33,8,0,UINT64_MAX,4096};s=NULL;failures[kinds[k]]=at;
        lie_status r=lie_cuda_qwen_state_create_dynamic_reserved(&c,&o,7,&s,&error);assert(r!=LIE_OK);
        memset(failures,0,sizeof(failures));if(s) {
            lie_cuda_qwen_cache_status z;ok(lie_cuda_qwen_state_cache_snapshot(s,&z,&error));assert(z.accounted_bytes<UINT64_C(1)<<32);
            assert(z.limit==8199 && z.capacity<=256 && (!z.capacity || z.accounted_bytes));
            ok(lie_cuda_qwen_state_close(&s,&error));
        }
        reset();++cases;
    }
    s=dynamic_create(8);failures[COPY]=calls[COPY]+1;
    /* No committed prefix => no copy. Create one accepted row first. */
    memset(failures,0,sizeof(failures));int32_t id=1;lie_cuda_qwen_state_ticket t;ok(lie_cuda_qwen_state_begin(s,&id,1,&t,&error));
    lie_cuda_span flag={0};CUDA(cudaMalloc(&flag.data,4));flag.bytes=4;CUDA(cudaMemsetAsync(flag.data,0,4,view(s).stream));
    ok(lie_cuda_qwen_state_seal(s,t,flag,&error));complete(s,t,view(s));ok(lie_cuda_qwen_state_resolve(s,t,1,&error));
    failures[COPY]=calls[COPY]+1;assert(lie_cuda_qwen_state_cache_ensure(s,257,&error)==LIE_BACKEND_FAILED && state(s).phase==LIE_QWEN_STATE_FAILED);
    memset(failures,0,sizeof(failures));ok(lie_cuda_qwen_state_close(&s,&error));CUDA(cudaFree(flag.data));reset();++cases;
    s=dynamic_create(8);cache_oom=1;ok(lie_cuda_qwen_state_cache_ensure(s,257,&error));
    assert(oom_clears==1 && last_error==cudaSuccess && state(s).phase==LIE_QWEN_STATE_IDLE);
    ok(lie_cuda_qwen_state_close(&s,&error));reset();++cases;
    /* A failed relocation poisons the byte owner, even when its pool reports
     * recoverable OOM; partial model state is retained for checked close. */
    s=dynamic_create(8);cache_oom=2;assert(lie_cuda_qwen_state_cache_ensure(s,257,&error)==LIE_BACKEND_FAILED);
    assert(oom_clears==2 && last_error==cudaSuccess && state(s).phase==LIE_QWEN_STATE_FAILED);
    ok(lie_cuda_qwen_state_close(&s,&error));reset();++cases;
    dynamic_fixture=0;return cases;
}
static unsigned dynamic_cycle_failures(void) {
    reset();original_dynamic=dynamic_fixture=1;lie_cuda_qwen_state *s=original_create();unsigned totals[NCALLS];memcpy(totals,calls,sizeof(totals));
    ok(lie_cuda_qwen_state_close(&s,&error));reset();unsigned cases=0;
    const unsigned kinds[]={GET,STREAM,EVENT,ALLOC,PIN,ZERO,DRAIN,HEAP};
    for(unsigned k=0;k<sizeof(kinds)/sizeof(*kinds);++k)for(unsigned at=1;at<=totals[kinds[k]];++at) {
        lie_qwen_mlx_config c=config();c.rms_epsilon=1e-5;lie_cuda_qwen_state_options o={8192,33,8,0,UINT64_MAX,UINT64_MAX};s=NULL;
        failures[kinds[k]]=at;assert(lie_cuda_qwen_cycle_create_dynamic_reserved(&c,&o,7,&s,&error)!=LIE_OK);
        memset(failures,0,sizeof(failures));if(s)ok(lie_cuda_qwen_state_close(&s,&error));reset();++cases;
    }
    original_dynamic=dynamic_fixture=0;return cases;
}
static lie_cuda_memory_options shared_options(void) {
    lie_cuda_memory_options o={.abi_version=LIE_CUDA_MEMORY_ABI,.struct_bytes=sizeof(o),
        .pool={LIE_CACHE_POOL_ABI,sizeof(lie_cache_pool_options),512,512,256u*1024u*1024u},.metadata_budget_bytes=UINT64_MAX};
    uint64_t bytes;ok(lie_cuda_memory_plan(&o,&bytes,&error));o.metadata_budget_bytes=bytes;return o;
}
static lie_cuda_memory *shared_create(void) {
    lie_cuda_memory_options o=shared_options();lie_cuda_memory *m=NULL;ok(lie_cuda_memory_create(&o,&m,&error));return m;
}
static lie_cuda_memory_status shared_status(lie_cuda_memory *m) {
    lie_cuda_memory_status z;ok(lie_cuda_memory_snapshot(m,&z,&error));return z;
}
static void *shared_other(void *p) {
    lie_cuda_memory *m=p;lie_cuda_memory_status z;void *queue=(void*)(uintptr_t)17;
    assert(lie_cuda_memory_pin(m,&queue,NULL)==LIE_WRONG_OWNER && queue==(void*)(uintptr_t)17);
    assert(lie_cuda_memory_snapshot(m,&z,NULL)==LIE_WRONG_OWNER);
    assert(lie_cuda_memory_close(&m,NULL)==LIE_WRONG_OWNER && m==p);return NULL;
}
static void shared_memory_lifecycle(void) {
    reset();dynamic_fixture=1;lie_cuda_memory_options o=shared_options();uint64_t unchanged=17;
    --o.metadata_budget_bytes;assert(lie_cuda_memory_plan(&o,&unchanged,&error)==LIE_RESOURCE_LIMIT && unchanged==17);++o.metadata_budget_bytes;
    lie_cuda_memory *m=shared_create();assert(streams==1 && !allocations && !calls[EVENT]);
    assert(shared_status(m).metadata_bytes==o.metadata_budget_bytes && !shared_status(m).pool.reserved_bytes);
    pthread_t thread;assert(!pthread_create(&thread,NULL,shared_other,m) && !pthread_join(thread,NULL));
    void *queue=NULL;ok(lie_cuda_memory_pin(m,&queue,&error));assert(queue==active && shared_status(m).pins==1);
    assert(lie_cuda_memory_close(&m,&error)==LIE_INVALID && m);
    device=1;void *sentinel=(void*)(uintptr_t)17;
    assert(lie_cuda_memory_pin(m,&sentinel,&error)==LIE_WRONG_OWNER && sentinel==(void*)(uintptr_t)17);
    assert(lie_cuda_memory_unpin(m,&error)==LIE_WRONG_OWNER && lie_cuda_memory_close(&m,&error)==LIE_WRONG_OWNER);device=0;
    void *a=NULL,*b=NULL;ok(lie_cuda_memory_allocate(m,4096,&a,&error));ok(lie_cuda_memory_allocate(m,4096,&b,&error));
    assert(shared_status(m).pool.requested_bytes==8192 && shared_status(m).pool.reserved_bytes==2u*1024u*1024u);
    assert(lie_cuda_memory_retire(m,(lie_cache_buffer){a,4095},&error)==LIE_INVALID);
    unsigned drains=calls[DRAIN],raw=calls[ALLOC],destroyed=calls[UNSTREAM],ev=calls[EVENT];
    CUDA(cudaMemsetAsync(a,0x37,4096,queue));CUDA(cudaMemcpyAsync(b,a,4096,cudaMemcpyDeviceToDevice,queue));
    ok(lie_cuda_memory_retire(m,(lie_cache_buffer){a,4096},&error));void *c=NULL;ok(lie_cuda_memory_allocate(m,4096,&c,&error));assert(c==a);
    CUDA(cudaMemsetAsync(c,0x55,4096,queue));ok(lie_cuda_memory_empty(m,&error));
    assert(calls[DRAIN]==drains && calls[ALLOC]==raw && calls[UNSTREAM]==destroyed && calls[EVENT]==ev);
    assert(active->completed<active->issued);CUDA(cudaStreamSynchronize(queue));
    for(unsigned i=0;i<4096;++i)assert(((unsigned char*)b)[i]==0x37 && ((unsigned char*)c)[i]==0x55);
    ok(lie_cuda_memory_unpin(m,&error));assert(lie_cuda_memory_unpin(m,&error)==LIE_INVALID);
    assert(lie_cuda_memory_close(&m,&error)==LIE_INVALID && m); /* Actual loans outlive queue pins. */
    ok(lie_cuda_memory_retire(m,(lie_cache_buffer){b,4096},&error));ok(lie_cuda_memory_retire(m,(lie_cache_buffer){c,4096},&error));
    assert(!shared_status(m).pool.allocated_bytes);ok(lie_cuda_memory_empty(m,&error));assert(!shared_status(m).pool.reserved_bytes);
    ok(lie_cuda_memory_close(&m,&error));reset();
    /* One raw OOM releases wholly idle segments before retry; repeated OOM
     * creates no output loan and leaves the allocator recoverable. */
    m=shared_create();a=NULL;ok(lie_cuda_memory_allocate(m,4096,&a,&error));ok(lie_cuda_memory_retire(m,(lie_cache_buffer){a,4096},&error));
    cache_oom=1;b=NULL;ok(lie_cuda_memory_allocate(m,2u*1024u*1024u,&b,&error));
    assert(oom_clears==1 && calls[ALLOC]==3 && shared_status(m).pool.reserved_bytes==20u*1024u*1024u);
    ok(lie_cuda_memory_retire(m,(lie_cache_buffer){b,2u*1024u*1024u},&error));ok(lie_cuda_memory_empty(m,&error));
    cache_oom=2;b=NULL;assert(lie_cuda_memory_allocate(m,2u*1024u*1024u,&b,&error)==LIE_RESOURCE_LIMIT && !b);
    assert(oom_clears==3 && !shared_status(m).failed && !shared_status(m).pool.reserved_bytes);
    ok(lie_cuda_memory_allocate(m,4096,&b,&error));ok(lie_cuda_memory_retire(m,(lie_cache_buffer){b,4096},&error));ok(lie_cuda_memory_close(&m,&error));reset();
    const unsigned close_faults[]={DRAIN,FREE,UNSTREAM};
    for(unsigned i=0;i<3;++i) {
        m=shared_create();a=NULL;ok(lie_cuda_memory_allocate(m,4096,&a,&error));ok(lie_cuda_memory_retire(m,(lie_cache_buffer){a,4096},&error));
        failures[close_faults[i]]=calls[close_faults[i]]+1;
        assert(lie_cuda_memory_close(&m,&error)==LIE_BACKEND_FAILED && m);sentinel=(void*)(uintptr_t)17;
        assert(lie_cuda_memory_pin(m,&sentinel,&error)==LIE_BACKEND_FAILED && sentinel==(void*)(uintptr_t)17);
        memset(failures,0,sizeof(failures));ok(lie_cuda_memory_close(&m,&error));reset();
    }
    for(unsigned i=1;i<=4;++i) {
        failures[HEAP]=i;assert(lie_cuda_memory_create(&o,&m,&error)==LIE_RESOURCE_LIMIT);
        memset(failures,0,sizeof(failures));ok(lie_cuda_memory_close(&m,&error));reset();
    }
    failures[STREAM]=1;assert(lie_cuda_memory_create(&o,&m,&error)==LIE_BACKEND_FAILED && m);
    memset(failures,0,sizeof(failures));ok(lie_cuda_memory_close(&m,&error));reset();dynamic_fixture=0;
    puts("Shared CUDA memory: exact budgets, ordered byte reuse, pins, wrong owner/device, OOM retry and 8 creation/retirement faults PASS (HOST STUB ONLY)");
}
static void shared_state_lifecycle(void) {
    unsigned fault_cases=0;
    for(unsigned head=0;head<2;++head)for(unsigned bits=0;bits<=8;bits+=4) {
        reset();dynamic_fixture=1;dynamic_head=head;lie_cuda_memory *m=shared_create();lie_cuda_qwen_state *slots[5]={0};
        lie_qwen_mlx_config cfg=config();lie_cuda_qwen_state_options o={8192,33,bits,0,UINT64_MAX,4096};
        for(unsigned i=0;i<5;++i) {
            ok(lie_cuda_qwen_state_create_dynamic_shared_reserved(&cfg,&o,7,m,&slots[i],&error));
            assert(view(slots[i]).stream==active && shared_status(m).pins==i+1 && calls[STREAM]==1);
            dynamic_bytes(slots[i],0,0);
        }
        assert(lie_cuda_memory_close(&m,&error)==LIE_INVALID && m);
        uint64_t total=0,layer=0;ok(lie_cuda_qwen_state_cache_bytes(slots[0],8199,&total,&layer,&error));
        assert(layer==(uint64_t)8199*(bits==4?832:bits==8?1344:2304)+2050u*256u && total==layer*(1u+head));
        total=17;layer=19;assert(lie_cuda_qwen_state_cache_bytes(slots[0],8200,&total,&layer,&error)==LIE_INVALID && total==17 && layer==19);
        assert(lie_cuda_qwen_state_cache_bytes(slots[0],1,&total,&total,&error)==LIE_INVALID && total==17);
        unsigned drains=calls[DRAIN],ev=calls[EVENT],stream_calls=calls[STREAM];
        ok(lie_cuda_qwen_state_hold(slots[0],&error));assert(lie_cuda_qwen_state_cache_resize(slots[0],256,&error)==LIE_INVALID);
        ok(lie_cuda_qwen_state_release(slots[0],&error));
        ok(lie_cuda_qwen_state_cache_resize(slots[0],256,&error));lie_cuda_qwen_cache_status z;ok(lie_cuda_qwen_state_cache_snapshot(slots[0],&z,&error));
        assert(z.version==1 && z.capacity==256 && z.allocated_bytes==shared_status(m).pool.allocated_bytes);
        ok(lie_cuda_qwen_state_cache_ensure(slots[0],256,&error));ok(lie_cuda_qwen_state_cache_snapshot(slots[0],&z,&error));assert(z.version==1);
        ok(lie_cuda_qwen_state_cache_ensure(slots[0],257,&error));ok(lie_cuda_qwen_state_cache_snapshot(slots[0],&z,&error));assert(z.version==2 && z.capacity==8192);
        ok(lie_cuda_qwen_state_reset(slots[0],&error));ok(lie_cuda_qwen_state_cache_resize(slots[0],256,&error));
        ok(lie_cuda_qwen_state_cache_snapshot(slots[0],&z,&error));assert(z.version==3 && z.capacity==256);
        assert(calls[DRAIN]==drains && calls[EVENT]==ev && calls[STREAM]==stream_calls);
        dynamic_bytes(slots[1],0,0); /* Another slot's loans survive grow/empty/shrink. */
        ok(lie_cuda_qwen_state_close(&slots[0],&error));assert(shared_status(m).pins==4 && calls[UNSTREAM]==0);
        ok(lie_cuda_qwen_state_create_dynamic_shared_reserved(&cfg,&o,7,m,&slots[0],&error));assert(calls[STREAM]==1);
        for(unsigned i=0;i<5;++i)ok(lie_cuda_qwen_state_close(&slots[i],&error));
        assert(!shared_status(m).pins && !shared_status(m).pool.allocated_bytes && shared_status(m).pool.reserved_bytes);
        ok(lie_cuda_memory_close(&m,&error));assert(calls[UNSTREAM]==1);reset();
    }
    dynamic_head=1;dynamic_fixture=1;lie_qwen_mlx_config cfg=config();lie_cuda_qwen_state_options o={8192,33,8,0,UINT64_MAX,4096};
    lie_cuda_memory *m=shared_create();unsigned before[NCALLS],counts[NCALLS];memcpy(before,calls,sizeof(before));lie_cuda_qwen_state *s=NULL;
    ok(lie_cuda_qwen_cycle_create_dynamic_shared_reserved(&cfg,&o,7,m,&s,&error));
    for(unsigned i=0;i<NCALLS;++i)counts[i]=calls[i]-before[i];
    ok(lie_cuda_qwen_state_close(&s,&error));ok(lie_cuda_memory_close(&m,&error));reset();
    const unsigned kinds[]={GET,EVENT,ALLOC,PIN,ZERO,COPY,DRAIN,HEAP};
    for(unsigned k=0;k<sizeof(kinds)/sizeof(kinds[0]);++k)for(unsigned at=1;at<=counts[kinds[k]];++at) {
        m=shared_create();failures[kinds[k]]=calls[kinds[k]]+at;
        assert(lie_cuda_qwen_cycle_create_dynamic_shared_reserved(&cfg,&o,7,m,&s,&error)!=LIE_OK);
        memset(failures,0,sizeof(failures));ok(lie_cuda_qwen_state_close(&s,&error));
        assert(!shared_status(m).pins && !shared_status(m).pool.allocated_bytes);ok(lie_cuda_memory_close(&m,&error));reset();++fault_cases;
    }
    dynamic_head=dynamic_fixture=0;
    printf("Shared CUDA state: 20 five-slot BF16/KV8/head ownership cases, force/no-op epochs, no resize wait/event, %u partial-cycle faults PASS (HOST STUB ONLY)\n",fault_cases);
}
#endif
int main(void) {
    plans();lifecycle();
#ifdef LIE_STATE_STUB
    reserved_lifecycle();
    original_lifecycle();
    original_dynamic=1;dynamic_fixture=1;original_lifecycle();original_dynamic=0;dynamic_fixture=0;
    unsigned cases=faults();printf("Session banks/frontier/history, completion/cancellation and %u failure boundaries: PASS (CPU STUB ONLY)\n",cases);
    dynamic_lifecycle();printf("Dynamic same-queue cache state and %u creation/copy failures: PASS (CPU BYTE STUB ONLY)\n",dynamic_failures());
    recycled_slots();
    printf("Dynamic original cycle state: %u partial-creation boundaries retained/closed PASS (HOST STUB ONLY)\n",dynamic_cycle_failures());
    dynamic_head=1;dynamic_lifecycle();recycled_slots();
    printf("Dynamic auxiliary head cache: %u creation/copy failures, physically owned zero-frontier KV8/BF16 planes PASS (HOST BYTE STUB ONLY)\n",dynamic_failures());
    printf("Dynamic original cycle with auxiliary head: %u partial-creation boundaries retained/closed PASS (HOST STUB ONLY)\n",dynamic_cycle_failures());dynamic_head=0;
    shared_memory_lifecycle();shared_state_lifecycle();
#else
    puts("Session banks/frontier/history and completion/cancellation: PASS (GPU BYTE FIXTURE, NOT INFERENCE)");
#endif
    return 0;
}
