/* SPDX-License-Identifier: MIT */
/* Actual C17 Buffers/shared allocator owners over inert CUDA metadata endpoints.
 * DEVICE payload is never allocated or dereferenced; no numerical CPU forward. */
#include "cuda_qwen_buffers_internal.h"
#include <cuda_runtime_api.h>
#include <assert.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static uint32_t calls,fail_at,segments,pins,events,streams,queued,syncs,windows_calls;
static int device;
static uintptr_t address=UINT64_C(0x100000000);
static struct { void *p;size_t bytes; } segments_live[512],pinned_live[32];
static void *compute_stream=(void*)(uintptr_t)0x7000;
static int fault(void);
#ifndef LIE_COLLECTIVE_FIXTURE
cudaError_t cudaThreadExchangeStreamCaptureMode(enum cudaStreamCaptureMode *mode) {
    assert(mode && *mode==cudaStreamCaptureModeRelaxed);return cudaSuccess;
}
cudaError_t cudaEventSynchronize(cudaEvent_t event) {
    assert(event);return cudaStreamSynchronize(compute_stream);
}
#ifdef LIE_QWB_DEFINE_EVENT_LINK_STUBS
cudaError_t cudaEventRecord(cudaEvent_t event,cudaStream_t stream) {
    assert(event && stream==compute_stream);return fault()?cudaErrorUnknown:cudaSuccess;
}
cudaError_t cudaEventQuery(cudaEvent_t event) {
    assert(event);return fault()?cudaErrorUnknown:cudaSuccess;
}
#endif
#endif
static int fault(void) { return ++calls==fail_at; }
void *__real_calloc(size_t,size_t);
void *__wrap_calloc(size_t n,size_t m) { return fault()?NULL:__real_calloc(n,m); }
static void *fake(uint64_t n) { address=(address+511)&~(uintptr_t)511;void *p=(void*)address;address+=n;return p; }
cudaError_t cudaGetDevice(int *p) { if(fault())return cudaErrorUnknown;*p=device;return cudaSuccess; }
cudaError_t cudaGetLastError(void) { return cudaSuccess; }
const char *cudaGetErrorString(cudaError_t ce) { (void)ce;return "Injected original buffer runtime failure"; }
cudaError_t cudaMalloc(void **p,size_t n) {
    if(fault())return cudaErrorUnknown;
    for(uint32_t i=0;i<512;++i)if(!segments_live[i].p) { *p=fake(n);segments_live[i].p=*p;segments_live[i].bytes=n;++segments;return cudaSuccess; }
    assert(0);return cudaErrorUnknown;
}
cudaError_t cudaFree(void *p) {
    assert(!queued);if(fault())return cudaErrorUnknown;
    for(uint32_t i=0;i<512;++i)if(segments_live[i].p==p) { segments_live[i].p=NULL;--segments;return cudaSuccess; }
    assert(0);return cudaErrorUnknown;
}
cudaError_t cudaMallocHost(void **p,size_t n) {
    if(fault())return cudaErrorUnknown;
    for(uint32_t i=0;i<32;++i)if(!pinned_live[i].p) { *p=malloc(n);assert(*p);memset(*p,0x7c,n);pinned_live[i].p=*p;pinned_live[i].bytes=n;++pins;return cudaSuccess; }
    assert(0);return cudaErrorUnknown;
}
cudaError_t cudaFreeHost(void *p) {
    assert(!queued);if(fault())return cudaErrorUnknown;
    for(uint32_t i=0;i<32;++i)if(pinned_live[i].p==p) { free(p);pinned_live[i].p=NULL;--pins;return cudaSuccess; }
    assert(0);return cudaErrorUnknown;
}
cudaError_t cudaMemsetAsync(void *p,int value,size_t n,cudaStream_t stream) {
    assert(stream==compute_stream && !value && n);if(fault())return cudaErrorUnknown;
    for(uint32_t i=0;i<512;++i) { uintptr_t base=(uintptr_t)segments_live[i].p,at=(uintptr_t)p;
        if(base && at>=base && at-base<=segments_live[i].bytes && n<=segments_live[i].bytes-(at-base)) { ++queued;return cudaSuccess; } }
    assert(0);return cudaErrorUnknown;
}
cudaError_t cudaStreamCreateWithFlags(cudaStream_t *out,unsigned flags) { assert(flags==cudaStreamNonBlocking && !streams);if(fault())return cudaErrorUnknown;*out=compute_stream;++streams;return cudaSuccess; }
cudaError_t cudaStreamDestroy(cudaStream_t s) { assert(s==compute_stream && streams==1 && !queued && !segments && !pins && !events);if(fault())return cudaErrorUnknown;--streams;return cudaSuccess; }
cudaError_t cudaStreamSynchronize(cudaStream_t s) { assert(s==compute_stream && streams==1);++syncs;if(fault())return cudaErrorUnknown;queued=0;return cudaSuccess; }
cudaError_t cudaEventCreateWithFlags(cudaEvent_t *out,unsigned flags) { assert(flags==cudaEventDisableTiming);if(fault())return cudaErrorUnknown;*out=malloc(1);assert(*out);++events;return cudaSuccess; }
cudaError_t cudaEventDestroy(cudaEvent_t ev) { assert(events && !queued);if(fault())return cudaErrorUnknown;free(ev);--events;return cudaSuccess; }
lie_status lie_cuda_qwen_buffer_windows_enqueue(lie_cuda_span p,uint32_t rows,uint32_t taps,void *stream,lie_error *e) {
    (void)e;assert(rows && taps==4 && p.bytes==(uint64_t)rows*taps*4 && stream==compute_stream);
    if(fault())return LIE_BACKEND_FAILED;
    ++queued;++windows_calls;return LIE_OK;
}
static lie_qwen_mlx_config configuration(void) {
    FILE *f=fopen(LIE_QWB_CONFIG,"rb");assert(f);char data[65536];size_t n=fread(data,1,sizeof(data),f);assert(n && n<sizeof(data) && !ferror(f));assert(!fclose(f));
    lie_qwen_mlx_config c;assert(lie_qwen_mlx_config_parse(data,n,NULL,0,&c,NULL)==LIE_OK);return c;
}
static lie_cuda_qwen_buffers_options options(const lie_qwen_mlx_config *c,uint32_t rows,uint32_t capacity,uint32_t prefill,uint32_t mp,uint32_t world) {
    return (lie_cuda_qwen_buffers_options){1,sizeof(lie_cuda_qwen_buffers_options),rows,capacity,prefill,mp,world,c->vocab/world,UINT64_MAX,UINT64_MAX,UINT64_MAX};
}
static lie_cuda_memory *memory(void) {
    lie_cuda_memory_options o={.abi_version=1,.struct_bytes=sizeof(o),.pool={1,sizeof(lie_cache_pool_options),512,128,UINT64_C(64)<<30},.metadata_budget_bytes=UINT64_MAX};
    lie_cuda_memory *m=NULL;assert(lie_cuda_memory_create(&o,&m,NULL)==LIE_OK);return m;
}
static void clean(lie_cuda_memory **m) { fail_at=0;assert(lie_cuda_memory_close(m,NULL)==LIE_OK);assert(!*m && !segments && !pins && !events && !streams && !queued); }
static void bind(const lie_qwen_mlx_config *c,const lie_cuda_qwen_buffers_view *v,uint32_t rows) {
    for(uint32_t inject=0;inject<2;++inject)for(uint32_t mlp=0;mlp<2;++mlp) {
        lie_cuda_hc_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=rows,.dims=c->hidden,.streams=c->hc_streams,.low=c->hc_lowrank,
            .has_inject=inject,.prefill=v->layout->options.prefill,.epsilon=(float)c->rms_epsilon,.stream=v->stream};
        lie_cuda_hc_sizes z;assert(lie_cuda_hc_layout(&a,&z,NULL)==LIE_OK);
        a.buffers[LIE_HC_SCALE]=(lie_cuda_span){fake(z.bytes[LIE_HC_SCALE]),z.bytes[LIE_HC_SCALE]};
        for(uint32_t i=LIE_HC_DOWN_WORDS;i<LIE_HC_BUFFER_COUNT;++i)a.buffers[i]=(lie_cuda_span){fake(z.bytes[i]),z.bytes[i]};
        assert(lie_cuda_qwen_buffers_hc_bind(v,mlp,&a,NULL)==LIE_OK);
        assert(a.buffers[LIE_HC_DOWN].data==v->tensors[a.prefill?(inject?LIE_QWB_DN:LIE_QWB_DN_MIX):LIE_QWB_PART].data);
        assert(a.buffers[LIE_HC_INJECT].data==(inject?v->tensors[mlp?LIE_QWB_INJ_M:LIE_QWB_INJ_A].data:NULL));
        lie_cuda_hc_args saved=a;a.rows=v->layout->options.rows+1;lie_cuda_hc_args refused=a;
        assert(lie_cuda_qwen_buffers_hc_bind(v,mlp,&a,NULL)==LIE_INVALID && !memcmp(&a,&refused,sizeof(a)));a=saved;
    }
    lie_cuda_moe_args a={.abi_version=1,.struct_bytes=sizeof(a),.dims=c->hidden,.width=c->moe_width,.input_stride=c->hidden,
        .plan={.abi_version=1,.struct_bytes=sizeof(lie_cuda_expert_plan),.rows=rows,
            .slots=c->top_k+1,.experts=c->experts+1,
            .prefill=v->layout->options.moe_prefill,.stream=v->stream},
        .launch={1,sizeof(lie_cuda_expert_launch),1,1,0}};
    lie_cuda_moe_sizes z;assert(lie_cuda_moe_pairs_layout(&a,&z,NULL)==LIE_OK);
    a.router=(lie_cuda_span){fake(z.router),z.router};a.gate_up=(lie_cuda_span){fake(z.gate_up),z.gate_up};a.down=(lie_cuda_span){fake(z.down),z.down};
    assert(lie_cuda_qwen_buffers_moe_bind(v,&a,NULL)==LIE_OK);
    assert(a.plan.counts.bytes==12 && v->tensors[LIE_QWB_MOE_COUNTS].bytes==8 && a.plan.items.data==v->tensors[LIE_QWB_MOE_ITEMS].data);
    assert(a.plan.rank.bytes==v->layout->tensors[LIE_QWB_MOE_RANK].bytes && a.pair_output.data==v->tensors[LIE_QWB_MOE_Y].data);
    a.plan.rows=v->layout->options.rows+1;lie_cuda_moe_args refused=a;assert(lie_cuda_qwen_buffers_moe_bind(v,&a,NULL)==LIE_INVALID && !memcmp(&a,&refused,sizeof(a)));
}
static void *wrong_owner(void *arg) {
    lie_cuda_qwen_buffers *b=arg,*copy=b;lie_cuda_qwen_buffers_view v;
    assert(lie_cuda_qwen_buffers_hold(b,&v,NULL)==LIE_WRONG_OWNER);assert(lie_cuda_qwen_buffers_close(&copy,NULL)==LIE_WRONG_OWNER && copy==b);return NULL;
}
static void owner_controls(const lie_qwen_mlx_config *c) {
    uint32_t good_create=0,good_close=0;
    for(uint32_t mode=0;mode<2;++mode) {
        lie_cuda_memory *m=memory();lie_cuda_qwen_buffers_options o=options(c,35,131072,mode,mode?2:1,1);lie_cuda_qwen_buffers *b=NULL;
        calls=0;uint32_t sync_before=syncs;assert(lie_cuda_qwen_buffers_create(c,&o,m,&b,NULL)==LIE_OK);if(mode)good_create=calls;
        assert(syncs==sync_before);
        assert(streams==1 && pins==6 && events==1 && queued && windows_calls==mode);
        lie_cuda_memory_status ms;assert(lie_cuda_memory_snapshot(m,&ms,NULL)==LIE_OK && ms.pins==1 && ms.pool.requested_bytes==b->layout.device_allocation_bytes);
        lie_cuda_qwen_buffers_view v;assert(lie_cuda_qwen_buffers_hold(b,&v,NULL)==LIE_OK);assert(v.layout==&b->layout && v.stream==compute_stream && v.staged_event);
        for(uint32_t i=0;i<LIE_QWB_COUNT;++i)if(v.layout->tensors[i].pinned)for(uint64_t j=0;j<v.tensors[i].bytes;++j)assert(!((unsigned char*)v.tensors[i].data)[j]);
        bind(c,&v,1);bind(c,&v,35);
        assert(lie_cuda_qwen_buffers_close(&b,NULL)==LIE_INVALID && b && streams==1 && pins==6 && events==1);
        assert(syncs==sync_before);
        assert(lie_cuda_qwen_buffers_hold(b,(lie_cuda_qwen_buffers_view*)&b->layout,NULL)==LIE_INVALID);
        assert(lie_cuda_qwen_buffers_hold(b,(lie_cuda_qwen_buffers_view*)v.tensors[LIE_QWB_PLE_HV].data,NULL)==LIE_INVALID);
        assert(lie_cuda_qwen_buffers_hold(b,NULL,NULL)==LIE_INVALID);
        device=1;assert(lie_cuda_qwen_buffers_release(b,NULL)==LIE_WRONG_OWNER);device=0;
        pthread_t thread;assert(!pthread_create(&thread,NULL,wrong_owner,b));assert(!pthread_join(thread,NULL));
        assert(lie_cuda_qwen_buffers_release(b,NULL)==LIE_OK);assert(lie_cuda_qwen_buffers_release(b,NULL)==LIE_INVALID);
        calls=0;assert(lie_cuda_qwen_buffers_close(&b,NULL)==LIE_OK && !b);if(mode)good_close=calls;
        assert(syncs==sync_before+1);
        assert(!queued && !pins && !events && streams==1);assert(lie_cuda_memory_snapshot(m,&ms,NULL)==LIE_OK && !ms.pins && !ms.pool.requested_bytes);clean(&m);
    }
    /* Exact runtime failures remain failures; every retained handle retries
     * checked close after injection is disabled. Real pool metadata is used. */
    for(uint32_t n=1;n<=good_create;++n) {
        lie_cuda_memory *m=memory();lie_cuda_qwen_buffers_options o=options(c,35,131072,1,2,1);lie_cuda_qwen_buffers *b=NULL;
        calls=0;fail_at=n;lie_status r=lie_cuda_qwen_buffers_create(c,&o,m,&b,NULL);assert(r!=LIE_OK);fail_at=0;
        if(b) { lie_cuda_qwen_buffers_status s;assert(lie_cuda_qwen_buffers_snapshot(b,&s,NULL)==LIE_OK && s.failed);assert(lie_cuda_qwen_buffers_close(&b,NULL)==LIE_OK && !b); }
        clean(&m);
    }
    for(uint32_t n=1;n<=good_close;++n) {
        lie_cuda_memory *m=memory();lie_cuda_qwen_buffers_options o=options(c,35,131072,1,2,1);lie_cuda_qwen_buffers *b=NULL;assert(lie_cuda_qwen_buffers_create(c,&o,m,&b,NULL)==LIE_OK);
        calls=0;fail_at=n;assert(lie_cuda_qwen_buffers_close(&b,NULL)!=LIE_OK && b);fail_at=0;
        lie_cuda_qwen_buffers_view v;assert(lie_cuda_qwen_buffers_hold(b,&v,NULL)==LIE_BACKEND_FAILED);
        assert(lie_cuda_qwen_buffers_close(&b,NULL)==LIE_OK && !b);clean(&m);
    }
    printf("Original Buffers: all tensors, real shared pool/queue, ownership/bind/zero controls, %u create and %u close faults PASS; HOST metadata only\n",good_create,good_close);
}
static void emit(const lie_qwen_mlx_config *c,const lie_cuda_qwen_buffers_options *o,const lie_cuda_qwen_buffers_layout *l) {
        printf("{\"rows\":%u,\"capacity\":%u,\"prefill\":%u,\"moe_override\":%u,\"world\":%u,\"head_vocab\":%u,\"config\":{",o->rows,o->capacity,o->prefill,o->moe_prefill,o->world,o->head_vocab);
#define C(name) printf("\"" #name "\":%u,",c->name)
        C(hidden);C(hc_streams);C(hc_lowrank);C(heads);C(head_dim);C(kv_heads);C(index_heads);C(index_dim);C(index_budget);C(index_ratio);C(key_heads);C(value_heads);C(conv_kernel);C(experts);C(top_k);C(moe_width);C(ngram_heads);C(ple_dim);
#undef C
        printf("\"linear_layers\":%u},\"device_tensor_bytes\":%llu,\"device_allocation_bytes\":%llu,\"pinned_bytes\":%llu,\"moe_tile\":%u,\"tensors\":[",l->linear_layers,(unsigned long long)l->device_tensor_bytes,(unsigned long long)l->device_allocation_bytes,(unsigned long long)l->pinned_bytes,l->moe_tile);
        uint32_t count=0;
        for(uint32_t id=0;id<LIE_QWB_COUNT;++id)if(l->tensors[id].rank) { const lie_cuda_qwen_buffer_tensor *s=&l->tensors[id];
            printf("%s{\"name\":\"%s\",\"dtype\":%u,\"pinned\":%u,\"initialization\":%u,\"bytes\":%llu,\"allocation_bytes\":%llu,\"shape\":[",count++?",":"",lie_cuda_qwen_buffer_name(id),s->dtype,s->pinned,s->initialization,(unsigned long long)s->bytes,(unsigned long long)s->allocation_bytes);
            for(uint32_t k=0;k<s->rank;++k)printf("%s%u",k?",":"",s->shape[k]);
            printf("]}"); }
        printf("]}");
}
static void oracle(const lie_qwen_mlx_config *c) {
    const uint32_t rows[]={1,7,35,256,2083},caps[]={2048,2049,131072,1048576};
    for(uint32_t i=0;i<5;++i)for(uint32_t j=0;j<4;++j)for(uint32_t pf=0;pf<2;++pf)for(uint32_t mp=0;mp<3;++mp)for(uint32_t world=1;world<=2;++world) {
        lie_cuda_qwen_buffers_options o=options(c,rows[i],caps[j],pf,mp,world);lie_cuda_qwen_buffers_layout l;assert(lie_cuda_qwen_buffers_plan(c,&o,&l,NULL)==LIE_OK);
        emit(c,&o,&l);putchar('\n');
    }
}
static lie_cuda_qwen_buffers_group_options group_options(const lie_qwen_mlx_config *c,uint32_t slots,uint32_t depth,uint32_t pr,uint32_t cap,uint32_t mtp,uint32_t converged) {
    return (lie_cuda_qwen_buffers_group_options){1,sizeof(lie_cuda_qwen_buffers_group_options),slots,depth,pr,cap,mtp,converged,c->vocab,UINT64_MAX,UINT64_MAX,UINT64_MAX};
}
static void group_oracle(const lie_qwen_mlx_config *c) {
    const uint32_t slots[]={1,5},depths[]={0,6},prompt[]={512,2048},caps[]={2048,262144,1048576};
    for(uint32_t i=0;i<2;++i)for(uint32_t j=0;j<2;++j)for(uint32_t k=0;k<2;++k)for(uint32_t q=0;q<3;++q)for(uint32_t mtp=0;mtp<2;++mtp)for(uint32_t cv=0;cv<2;++cv) {
        lie_cuda_qwen_buffers_group_options o=group_options(c,slots[i],depths[j],prompt[k],caps[q],mtp,cv);lie_cuda_qwen_buffers_group_layout l;
        assert(lie_cuda_qwen_buffers_group_plan(c,&o,&l,NULL)==LIE_OK);
        printf("{\"slots\":%u,\"depth\":%u,\"prefill_rows\":%u,\"capacity\":%u,\"has_mtp\":%u,\"converged\":%u,\"device_tensor_bytes\":%llu,\"device_allocation_bytes\":%llu,\"pinned_bytes\":%llu,\"roles\":[",o.slots,o.depth,o.prefill_rows,o.capacity,mtp,cv,(unsigned long long)l.device_tensor_bytes,(unsigned long long)l.device_allocation_bytes,(unsigned long long)l.pinned_bytes);
        for(uint32_t role=0;role<LIE_QWB_GROUP_COUNT;++role) { if(role)putchar(',');if(!l.present[role])printf("null");else emit(c,&l.roles[role].options,&l.roles[role]); }
        printf("]}\n");
    }
}
static void *wrong_group_owner(void *arg) {
    lie_cuda_qwen_buffers_group *g=arg,*copy=g;lie_cuda_qwen_buffers_view v;
    assert(lie_cuda_qwen_buffers_group_hold(g,LIE_QWB_DECODE,&v,NULL)==LIE_WRONG_OWNER);
    assert(lie_cuda_qwen_buffers_group_close(&copy,NULL)==LIE_WRONG_OWNER && copy==g);return NULL;
}
static void group_controls(const lie_qwen_mlx_config *c) {
    uint32_t good_create=0,good_close=0;
    for(uint32_t mtp=0;mtp<2;++mtp)for(uint32_t cv=0;cv<2;++cv) {
        lie_cuda_memory *m=memory();lie_cuda_qwen_buffers_group_options o=group_options(c,5,6,2048,131072,mtp,cv);
        lie_cuda_qwen_buffers_group_layout l;assert(lie_cuda_qwen_buffers_group_plan(c,&o,&l,NULL)==LIE_OK);
        assert(l.roles[LIE_QWB_DECODE].options.rows==35 && l.roles[LIE_QWB_PREFILL].options.rows==2048+cv*35 && l.present[LIE_QWB_DRAFT]==mtp);
        assert(l.device_allocation_bytes==l.device_tensor_bytes+4*(2+mtp));
        lie_cuda_qwen_buffers_group *g=NULL;calls=0;uint32_t sync_before=syncs;
        assert(lie_cuda_qwen_buffers_group_create(c,&o,m,&g,NULL)==LIE_OK);if(mtp && cv)good_create=calls;
        assert(streams==1 && pins==6*(2+mtp) && events==2+mtp && syncs==sync_before);
        lie_cuda_memory_status ms;assert(lie_cuda_memory_snapshot(m,&ms,NULL)==LIE_OK && ms.pins==2+mtp && ms.pool.requested_bytes==l.device_allocation_bytes);
        for(uint32_t role=0;role<LIE_QWB_GROUP_COUNT;++role) {
            lie_cuda_qwen_buffers_view v;
            if(!l.present[role]) { assert(lie_cuda_qwen_buffers_group_hold(g,role,&v,NULL)==LIE_INVALID);continue; }
            assert(lie_cuda_qwen_buffers_group_hold(g,role,&v,NULL)==LIE_OK && v.stream==compute_stream);
            bind(c,&v,1);
            assert(lie_cuda_qwen_buffers_group_close(&g,NULL)==LIE_INVALID && g && pins==6*(2+mtp) && events==2+mtp && syncs==sync_before);
            assert(lie_cuda_qwen_buffers_group_hold(g,role,(lie_cuda_qwen_buffers_view*)g,NULL)==LIE_INVALID);
            uint32_t other=role==LIE_QWB_PREFILL?LIE_QWB_DECODE:LIE_QWB_PREFILL;
            assert(lie_cuda_qwen_buffers_group_hold(g,role,(lie_cuda_qwen_buffers_view*)g->roles[other]->tensors[LIE_QWB_PLE_HV].data,NULL)==LIE_INVALID);
            assert(lie_cuda_qwen_buffers_group_release(g,role,NULL)==LIE_OK);
        }
        pthread_t thread;assert(!pthread_create(&thread,NULL,wrong_group_owner,g));assert(!pthread_join(thread,NULL));
        device=1;lie_cuda_qwen_buffers_view v;assert(lie_cuda_qwen_buffers_group_hold(g,0,&v,NULL)==LIE_WRONG_OWNER);device=0;
        calls=0;assert(lie_cuda_qwen_buffers_group_close(&g,NULL)==LIE_OK && !g);if(mtp && cv)good_close=calls;
        assert(syncs==sync_before+1 && !pins && !events && !queued && streams==1);clean(&m);
    }
    for(uint32_t n=1;n<=good_create;++n) {
        lie_cuda_memory *m=memory();lie_cuda_qwen_buffers_group_options o=group_options(c,5,6,2048,131072,1,1);lie_cuda_qwen_buffers_group *g=NULL;
        calls=0;fail_at=n;assert(lie_cuda_qwen_buffers_group_create(c,&o,m,&g,NULL)!=LIE_OK);fail_at=0;
        if(g)assert(lie_cuda_qwen_buffers_group_close(&g,NULL)==LIE_OK && !g);
        clean(&m);
    }
    for(uint32_t n=1;n<=good_close;++n) {
        lie_cuda_memory *m=memory();lie_cuda_qwen_buffers_group_options o=group_options(c,5,6,2048,131072,1,1);lie_cuda_qwen_buffers_group *g=NULL;
        assert(lie_cuda_qwen_buffers_group_create(c,&o,m,&g,NULL)==LIE_OK);calls=0;fail_at=n;
        assert(lie_cuda_qwen_buffers_group_close(&g,NULL)!=LIE_OK && g);fail_at=0;lie_cuda_qwen_buffers_view v;
        assert(lie_cuda_qwen_buffers_group_hold(g,0,&v,NULL)==LIE_BACKEND_FAILED);
        assert(lie_cuda_qwen_buffers_group_close(&g,NULL)==LIE_OK && !g);clean(&m);
    }
    lie_cuda_qwen_buffers_group_options o=group_options(c,5,6,2048,131072,1,1);lie_cuda_qwen_buffers_group_layout l,refused,saved;
    assert(lie_cuda_qwen_buffers_group_plan(c,&o,&l,NULL)==LIE_OK);memset(&refused,0x7c,sizeof(refused));saved=refused;
    for(uint32_t type=0;type<3;++type) {
        lie_cuda_qwen_buffers_group_options small=o;
        if(type==0)small.device_budget_bytes=l.device_allocation_bytes-1;else if(type==1)small.pinned_budget_bytes=l.pinned_bytes-1;else small.metadata_budget_bytes=l.metadata_bytes-1;
        assert(lie_cuda_qwen_buffers_group_plan(c,&small,&refused,NULL)==LIE_RESOURCE_LIMIT && !memcmp(&refused,&saved,sizeof(saved)));
        lie_cuda_memory *m=memory();lie_cuda_qwen_buffers_group *g=NULL;calls=0;
        assert(lie_cuda_qwen_buffers_group_create(c,&small,m,&g,NULL)==LIE_RESOURCE_LIMIT && !g && !calls);clean(&m);
    }
    printf("Original buffer group: complete decode/draft/prefill resources, one queue/drain, 35/2083 rows, %u create and %u close faults PASS; HOST metadata only\n",good_create,good_close);
}

int main(int argc,char **argv) {
    lie_qwen_mlx_config c=configuration();if(argc==2 && !strcmp(argv[1],"--oracle-group")) { group_oracle(&c);return 0; }if(argc==2 && !strcmp(argv[1],"--oracle")) { oracle(&c);return 0; }assert(argc==1);
    lie_cuda_qwen_buffers_options o=options(&c,35,131072,1,2,1);lie_cuda_qwen_buffers_layout good,refused,saved;assert(lie_cuda_qwen_buffers_plan(&c,&o,&good,NULL)==LIE_OK);
    assert(good.device_allocation_bytes==good.device_tensor_bytes+4 && good.pinned_bytes && good.linear_layers==36 && good.attention_chunks==5 && good.options.moe_prefill==1);
    memset(&refused,0x7c,sizeof(refused));saved=refused;
    for(uint32_t type=0;type<3;++type) { lie_cuda_qwen_buffers_options small=o;
        if(type==0)small.device_budget_bytes=good.device_allocation_bytes-1;else if(type==1)small.pinned_budget_bytes=good.pinned_bytes-1;else small.metadata_budget_bytes=good.metadata_bytes-1;
        assert(lie_cuda_qwen_buffers_plan(&c,&small,&refused,NULL)==LIE_RESOURCE_LIMIT && !memcmp(&refused,&saved,sizeof(saved)));
        lie_cuda_memory *m=memory();lie_cuda_qwen_buffers *b=NULL;calls=0;
        assert(lie_cuda_qwen_buffers_create(&c,&small,m,&b,NULL)==LIE_RESOURCE_LIMIT && !b && !calls);clean(&m);
    }
    o.rows=0;assert(lie_cuda_qwen_buffers_plan(&c,&o,&refused,NULL)==LIE_INVALID && !memcmp(&refused,&saved,sizeof(saved)));
    owner_controls(&c);group_controls(&c);return 0;
}
