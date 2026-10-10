/* SPDX-License-Identifier: MIT */
/* Session ownership only: all numerical state production stays on the GPU. */
#include "cuda_qwen_state_internal.h"
#include "cuda_qwen_cycle_internal.h"
#include <cuda_runtime_api.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static lie_status fail(lie_error *e,lie_status s,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return s; }
static lie_status result(lie_cuda_qwen_state *s,cudaError_t code,lie_error *e) {
    if(code==cudaSuccess)return LIE_OK;
    s->status.phase=LIE_QWEN_STATE_FAILED;
    if(e)snprintf(e->message,sizeof(e->message),"CUDA session operation failed: %s",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
static lie_status owner(lie_cuda_qwen_state *s,int allow_failed,lie_error *e) {
    if(!s)return fail(e,LIE_INVALID,"Missing CUDA session state");
    if(!pthread_equal(s->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"CUDA session belongs to another thread");
    int device;lie_status r=result(s,cudaGetDevice(&device),e);if(r!=LIE_OK)return r;
    if(device!=s->device)return fail(e,LIE_WRONG_OWNER,"CUDA session belongs to another device");
    if(!allow_failed && s->status.phase==LIE_QWEN_STATE_FAILED)return fail(e,LIE_BACKEND_FAILED,"CUDA session state is poisoned");
    return LIE_OK;
}
static int ticket(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t) { return t.owner==s && t.generation && t.generation==s->status.generation; }
static lie_cuda_span span(lie_cuda_qwen_state *s,lie_qwen_region r) { return r.bytes?(lie_cuda_span){(char*)s->arena+r.offset,r.bytes}:(lie_cuda_span){0}; }
static lie_status zero(lie_cuda_qwen_state *s,lie_qwen_region r,lie_error *e) { return r.bytes?result(s,cudaMemsetAsync(span(s,r).data,0,(size_t)r.bytes,s->stream),e):LIE_OK; }
static lie_status raw_allocate(void *ctx,uint64_t bytes,void **out,lie_error *e) {
    lie_cuda_qwen_state *s=ctx;cudaError_t ce=cudaMalloc(out,(size_t)bytes);
    if(ce==cudaErrorMemoryAllocation && !*out) {
        (void)cudaGetLastError(); /* Native allocator forgives this OOM. */
        if(e)snprintf(e->message,sizeof(e->message),"CUDA cache segment allocation exhausted device memory");
        return LIE_RESOURCE_LIMIT;
    }
    return result(s,ce,e);
}
static lie_status raw_release(void *ctx,lie_cache_buffer v,lie_error *e) {
    return result(ctx,cudaFree(v.data),e);
}
static lie_status cache_drain(void *ctx,lie_error *e) {
    lie_cuda_qwen_state *s=ctx;return result(s,cudaStreamSynchronize(s->stream),e);
}
static lie_status cache_allocate(void *ctx,uint64_t bytes,void **out,lie_error *e) {
    lie_cuda_qwen_state *s=ctx;
    return s->memory?lie_cuda_memory_allocate(s->memory,bytes,out,e):lie_cache_pool_allocate(s->cache_pool,bytes,out,e);
}
static lie_status cache_retire(void *ctx,lie_cache_buffer v,lie_error *e) {
    lie_cuda_qwen_state *s=ctx;
    return s->memory?lie_cuda_memory_retire(s->memory,v,e):lie_cache_pool_retire(s->cache_pool,v,e);
}
static lie_status cache_zero(void *ctx,lie_cache_buffer v,lie_error *e) {
    lie_cuda_qwen_state *s=ctx;return result(s,cudaMemsetAsync(v.data,0,(size_t)v.bytes,s->stream),e);
}
static lie_status cache_copy(void *ctx,lie_cache_buffer to,lie_cache_buffer from,uint64_t bytes,lie_error *e) {
    lie_cuda_qwen_state *s=ctx;return result(s,cudaMemcpyAsync(to.data,from.data,(size_t)bytes,cudaMemcpyDeviceToDevice,s->stream),e);
}
static lie_status cache_submit(lie_cuda_qwen_state *s,lie_error *e) {
    uint32_t done=0;
    while(!done) { lie_status r=lie_cache_storage_step(s->cache_owner,&done,e);if(r!=LIE_OK) { s->status.phase=LIE_QWEN_STATE_FAILED;return r; } }
    uint32_t at=0;
    for(uint32_t i=0;i<s->config.layers;++i)if(s->config.layer_types[i]==LIE_QWEN_ATTENTION) {
        lie_cache_buffer v[6];
        for(uint32_t p=0;p<6;++p) { lie_status r=lie_cache_storage_borrow(s->cache_owner,at,p,&v[p],e);if(r!=LIE_OK)return r; }
        lie_cuda_qwen_layer_state *l=&s->layer[i];
        l->k=(lie_cuda_span){v[0].data,v[0].bytes};l->v=(lie_cuda_span){v[1].data,v[1].bytes};
        l->k_scales=s->options.kv_bits?(lie_cuda_span){v[2].data,v[2].bytes}:(lie_cuda_span){0};
        l->v_scales=s->options.kv_bits?(lie_cuda_span){v[3].data,v[3].bytes}:(lie_cuda_span){0};
        l->index_keys=(lie_cuda_span){v[4].data,v[4].bytes};l->pooled=(lie_cuda_span){v[5].data,v[5].bytes};++at;
    }
    if(s->config.mtp_layers) {
        lie_cache_buffer v[6];
        for(uint32_t p=0;p<6;++p) { lie_status r=lie_cache_storage_borrow(s->cache_owner,at,p,&v[p],e);if(r!=LIE_OK)return r; }
        s->auxiliary_cache=(lie_cuda_qwen_layer_state){
            .k={v[0].data,v[0].bytes},.v={v[1].data,v[1].bytes},
            .k_scales=s->options.kv_bits?(lie_cuda_span){v[2].data,v[2].bytes}:(lie_cuda_span){0},
            .v_scales=s->options.kv_bits?(lie_cuda_span){v[3].data,v[3].bytes}:(lie_cuda_span){0},
            .index_keys={v[4].data,v[4].bytes},.pooled={v[5].data,v[5].bytes}};
    }
    return LIE_OK;
}
static lie_status cache_create(lie_cuda_qwen_state *s,lie_error *e) {
    lie_cache_storage_options o;lie_cache_plane planes[6];lie_cache_pool_options pool;uint64_t metadata;
    lie_status r=lie_qwen_cache_geometry(&s->config,&s->options,s->layout.cache_capacity,&o,planes,&pool,&metadata,e);if(r!=LIE_OK)return r;
    lie_cache_pool_ops p={1,sizeof(p),raw_allocate,raw_release,cache_drain};
    if(!s->memory) { r=lie_cache_pool_create(&pool,&p,s,&s->cache_pool,e);if(r!=LIE_OK)return r; }
    lie_cache_storage_ordered_ops ops={1,sizeof(ops),cache_allocate,cache_zero,cache_copy,cache_drain,cache_retire};
    uint32_t parts[2]={s->layout.sizes.attention_layers,1};
    r=s->config.mtp_layers?lie_cache_storage_create_ordered_partitioned(&o,planes,parts,2,&ops,s,&s->cache_owner,e):
        lie_cache_storage_create_ordered(&o,planes,&ops,s,&s->cache_owner,e);
    return r==LIE_OK?cache_submit(s,e):r;
}
static lie_status create(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,uint32_t reserve,uint32_t dynamic,lie_cuda_memory *memory,lie_cuda_qwen_state **out,lie_error *e) {
    if(!out || *out)return fail(e,LIE_INVALID,"Invalid CUDA session destination");
    lie_qwen_state_layout layout;lie_status r=dynamic?lie_cuda_qwen_state_layout_dynamic(c,o,reserve,&layout,e):lie_cuda_qwen_state_layout_reserved(c,o,reserve,&layout,e);if(r!=LIE_OK)return r;
    lie_cuda_qwen_state_sizes total=layout.sizes;
    if(dynamic) { r=lie_cuda_qwen_state_plan_dynamic_reserved(c,o,reserve,&total,e);if(r!=LIE_OK)return r; }
    if(total.device_bytes>o->device_budget_bytes || total.pinned_bytes>o->pinned_budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"CUDA session exceeds state budget");
    int device;cudaError_t ce=cudaGetDevice(&device);if(ce!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,"Cannot determine CUDA session device");
    lie_cuda_qwen_state *s=calloc(1,sizeof(*s));if(!s)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate CUDA session metadata");
    s->config=*c;s->options=*o;s->layout=layout;s->owner=pthread_self();s->device=device;s->dynamic_cache=dynamic;s->status.phase=LIE_QWEN_STATE_FAILED;*out=s;
    cudaStream_t stream=NULL;cudaEvent_t event=NULL;
    if(memory) { r=lie_cuda_memory_pin(memory,&s->stream,e);if(r!=LIE_OK)return r;s->memory=memory; }
    else { r=result(s,cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),e);s->stream=stream;if(r!=LIE_OK)return r; }
    r=result(s,cudaEventCreateWithFlags(&event,cudaEventDisableTiming),e);s->event=event;if(r!=LIE_OK)return r;
    r=memory?lie_cuda_memory_allocate(memory,layout.sizes.device_bytes,&s->arena,e):result(s,cudaMalloc(&s->arena,(size_t)layout.sizes.device_bytes),e);if(r!=LIE_OK)return r;
    r=result(s,cudaMallocHost((void**)&s->host,(size_t)layout.sizes.pinned_bytes),e);if(r!=LIE_OK)return r;
    memset(s->host,0,(size_t)layout.sizes.pinned_bytes);
    r=zero(s,layout.position,e);if(r!=LIE_OK)return r;
    for(unsigned i=0;i<c->layers;++i) {
        lie_qwen_state_layer_layout *l=&layout.layer[i];lie_cuda_qwen_layer_state *v=&s->layer[i];
        for(unsigned j=0;j<2;++j) {
            v->recurrent[j]=span(s,l->recurrent[j]);v->convolution[j]=span(s,l->convolution[j]);
            r=zero(s,l->recurrent[j],e);if(r!=LIE_OK)return r;r=zero(s,l->convolution[j],e);if(r!=LIE_OK)return r;
        }
#define MAP(name) v->name=span(s,l->name)
        MAP(k);MAP(v);
        if(o->kv_bits) { MAP(k_scales);MAP(v_scales); }
        else { v->k_scales=(lie_cuda_span){0};v->v_scales=(lie_cuda_span){0}; }
        MAP(index_keys);MAP(pooled);
#undef MAP
        if(!dynamic) {
            r=zero(s,l->k,e);if(r!=LIE_OK)return r;
            r=zero(s,l->v,e);if(r!=LIE_OK)return r;
            r=zero(s,l->k_scales,e);if(r!=LIE_OK)return r;
            r=zero(s,l->v_scales,e);if(r!=LIE_OK)return r;
            r=zero(s,l->index_keys,e);if(r!=LIE_OK)return r;
            r=zero(s,l->pooled,e);if(r!=LIE_OK)return r;
        }
    }
    for(unsigned i=0;i<c->ple_count;++i)for(unsigned j=0;j<2;++j) { s->ple[i].tail[j]=span(s,layout.tail[i][j]);r=zero(s,layout.tail[i][j],e);if(r!=LIE_OK)return r; }
    if(dynamic) { r=cache_create(s,e);if(r!=LIE_OK)return r; }
    r=result(s,cudaStreamSynchronize(s->stream),e);if(r!=LIE_OK)return r;
    if(c->ple_count)for(unsigned i=0;i<c->ngram_size-1;++i)s->history[i]=(int32_t)c->ple_eos;
    s->status.phase=LIE_QWEN_STATE_IDLE;return LIE_OK;
}
lie_status lie_cuda_qwen_state_create_reserved(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,uint32_t reserve,lie_cuda_qwen_state **out,lie_error *e) {
    return create(c,o,reserve,0,NULL,out,e);
}
lie_status lie_cuda_qwen_state_create_dynamic_reserved(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,uint32_t reserve,lie_cuda_qwen_state **out,lie_error *e) {
    return create(c,o,reserve,1,NULL,out,e);
}
lie_status lie_cuda_qwen_state_create_dynamic_shared_reserved(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,uint32_t reserve,lie_cuda_memory *memory,lie_cuda_qwen_state **out,lie_error *e) {
    if(!memory)return fail(e,LIE_INVALID,"Missing shared CUDA memory owner");
    return create(c,o,reserve,1,memory,out,e);
}
lie_status lie_cuda_qwen_state_create(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,lie_cuda_qwen_state **out,lie_error *e) {
    return lie_cuda_qwen_state_create_reserved(c,o,0,out,e);
}
lie_status lie_cuda_qwen_state_cache_capacity(lie_cuda_qwen_state *s,uint32_t *out,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;
    if(!out)return fail(e,LIE_INVALID,"Missing physical cache capacity output");
    if(s->cache_owner) { lie_cache_storage_status z;r=lie_cache_storage_snapshot(s->cache_owner,&z,e);if(r!=LIE_OK)return r;*out=z.positions; }
    else *out=s->layout.cache_capacity;
    return LIE_OK;
}
lie_status lie_cuda_qwen_state_cache_snapshot(lie_cuda_qwen_state *s,lie_cuda_qwen_cache_status *out,lie_error *e) {
    lie_status r=owner(s,1,e);if(r!=LIE_OK)return r;if(!out)return fail(e,LIE_INVALID,"Missing cache geometry output");
    lie_cuda_qwen_cache_status z={.capacity=s->dynamic_cache?0:s->layout.cache_capacity,.limit=s->layout.cache_capacity,
        .accounted_bytes=s->layout.sizes.cache_bytes,.payload_bytes=s->layout.sizes.cache_bytes,
        .allocated_bytes=s->layout.sizes.cache_bytes,.reserved_bytes=s->layout.sizes.cache_bytes};
    if(s->cache_owner) {
        lie_cache_storage_status a;lie_cache_pool_status p;
        r=lie_cache_storage_snapshot(s->cache_owner,&a,e);if(r!=LIE_OK)return r;
        if(s->memory) { lie_cuda_memory_status m;r=lie_cuda_memory_snapshot(s->memory,&m,e);if(r!=LIE_OK)return r;p=m.pool; }
        else r=lie_cache_pool_snapshot(s->cache_pool,&p,e);
        if(r!=LIE_OK)return r;
        z.capacity=a.positions;z.version=a.version;z.payload_bytes=a.live_bytes;
        uint64_t layers=s->layout.sizes.attention_layers+(s->config.mtp_layers!=0),row=s->options.kv_bits?128u*s->options.kv_bits+320u:2304u;
        z.accounted_bytes=layers*((uint64_t)a.positions*row+((uint64_t)a.positions+3u)/4u*256u);
        z.allocated_bytes=p.allocated_bytes;z.reserved_bytes=p.reserved_bytes;
    }
    *out=z;return LIE_OK;
}
lie_status lie_cuda_qwen_state_cache_ensure(lie_cuda_qwen_state *s,uint32_t needed,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;
    if(s->status.phase!=LIE_QWEN_STATE_IDLE || s->status.holds || needed>s->layout.cache_capacity)
        return fail(e,LIE_INVALID,"CUDA cache cannot grow with active work or outside its limit");
    if(!s->cache_owner)return LIE_OK;
    lie_cache_storage_status before;r=lie_cache_storage_snapshot(s->cache_owner,&before,e);if(r!=LIE_OK)return r;
    uint32_t keep[LIE_QWEN_MLX_LAYERS+1],layers=s->layout.sizes.attention_layers;
    for(uint32_t i=0;i<layers;++i)keep[i]=s->status.position;
    /* Drafting is not selected here: the owned head's committed length stays
     * zero, as in original AR. No copies of the base frontier into this head. */
    if(s->config.mtp_layers)keep[layers++]=0;
    r=lie_cache_storage_ensure_layers(s->cache_owner,needed,keep,layers,e);if(r!=LIE_OK)return r;
    if(needed<=before.positions)return LIE_OK;
    r=cache_submit(s,e);if(r==LIE_OK)r=s->memory?lie_cuda_memory_empty(s->memory,e):lie_cache_pool_empty(s->cache_pool,e);
    if(r!=LIE_OK)s->status.phase=LIE_QWEN_STATE_FAILED;
    return r;
}
lie_status lie_cuda_qwen_state_cache_bytes(lie_cuda_qwen_state *s,uint32_t capacity,uint64_t *total,uint64_t *layer,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;
    if(!s->dynamic_cache || !total || !layer || total==layer || capacity>s->layout.cache_capacity)
        return fail(e,LIE_INVALID,"Invalid original CUDA cache byte geometry");
    uint64_t row=s->options.kv_bits?128u*s->options.kv_bits+320u:2304u;
    uint64_t one=(uint64_t)capacity*row+((uint64_t)capacity+3u)/4u*256u;
    *total=one*(s->layout.sizes.attention_layers+(s->config.mtp_layers!=0));*layer=one;return LIE_OK;
}
lie_status lie_cuda_qwen_state_cache_resize(lie_cuda_qwen_state *s,uint32_t capacity,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;
    uint32_t first=s->layout.cache_capacity<256?s->layout.cache_capacity:256;
    if(!s->dynamic_cache || !s->cache_owner || s->status.phase!=LIE_QWEN_STATE_IDLE || s->status.holds ||
       capacity<first || capacity>s->layout.cache_capacity || capacity<s->status.position)
        return fail(e,LIE_INVALID,"CUDA cache resize requires retired work and a valid accepted frontier");
    uint32_t keep[LIE_QWEN_MLX_LAYERS+1],layers=s->layout.sizes.attention_layers;
    for(uint32_t i=0;i<layers;++i)keep[i]=s->status.position;
    if(s->config.mtp_layers)keep[layers++]=0;
    r=lie_cache_storage_resize_layers(s->cache_owner,capacity,keep,layers,e);
    if(r==LIE_OK)r=cache_submit(s,e);
    if(r!=LIE_OK && r!=LIE_INVALID && r!=LIE_RESOURCE_LIMIT)s->status.phase=LIE_QWEN_STATE_FAILED;
    return r;
}
lie_status lie_cuda_qwen_state_reset(lie_cuda_qwen_state *s,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;
    if(s->status.phase!=LIE_QWEN_STATE_IDLE || s->status.holds || s->options.rope_axes)
        return fail(e,LIE_INVALID,"CUDA text state reset requires a retired idle context without loans");
    if(s->cycle) {
        lie_pending_rows_status p;r=lie_pending_rows_snapshot(s->cycle->core,&p,e);if(r!=LIE_OK)return r;
        if(s->cycle->attached || p.phase!=LIE_PENDING_IDLE || p.registered_streams!=1)
            return fail(e,LIE_INVALID,"CUDA text state still retains an active pending cycle");
    }
    /* State.reset does not clear KV/index/pool buffers, reallocate them or
     * reset the cache epoch. It resets only the retired accepted context. */
    for(uint32_t i=0;i<s->config.layers;++i)for(uint32_t j=0;j<2;++j) {
        r=zero(s,s->layout.layer[i].convolution[j],e);if(r!=LIE_OK)return r;
        r=zero(s,s->layout.layer[i].recurrent[j],e);if(r!=LIE_OK)return r;
    }
    for(uint32_t i=0;i<s->config.ple_count;++i)for(uint32_t j=0;j<2;++j) {
        r=zero(s,s->layout.tail[i][j],e);if(r!=LIE_OK)return r;
    }
    r=zero(s,s->layout.position,e);if(r!=LIE_OK)return r;
    if(s->cycle) {
        /* Retire this context's final pending row without replaying it into
         * the next request. Shared scratch parity/generations stay monotonic. */
        r=lie_pending_rows_remove(s->cycle->core,1,1,e);
        if(r==LIE_OK)r=lie_pending_rows_add(s->cycle->core,1,e);
        if(r!=LIE_OK) { s->status.phase=LIE_QWEN_STATE_FAILED;return r; }
        s->cycle->decode_seen=s->cycle->selected=0;s->cycle->mode=1;
    }
    memset(s->history,0,sizeof(s->history));memset(s->candidate_history,0,sizeof(s->candidate_history));
    if(s->config.ple_count)for(uint32_t i=0;i<s->config.ngram_size-1;++i)s->history[i]=(int32_t)s->config.ple_eos;
    uint64_t generation=s->status.generation;
    s->status=(lie_cuda_qwen_state_status){.generation=generation,.phase=LIE_QWEN_STATE_IDLE};
    return LIE_OK;
}
lie_status lie_cuda_qwen_state_recycle(lie_cuda_qwen_state *s,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;
    if(!s->dynamic_cache || !s->cache_owner)return fail(e,LIE_INVALID,"CUDA slot recycle requires dynamic text cache ownership");
    r=lie_cuda_qwen_state_reset(s,e);if(r!=LIE_OK)return r;
    lie_cache_storage_status z;r=lie_cache_storage_snapshot(s->cache_owner,&z,e);if(r!=LIE_OK)return r;
    if(z.positions<=256)return LIE_OK;
    uint32_t keep[LIE_QWEN_MLX_LAYERS+1]={0};
    uint32_t layers=s->layout.sizes.attention_layers+(s->config.mtp_layers!=0);
    uint32_t first=s->layout.cache_capacity<256?s->layout.cache_capacity:256;
    r=lie_cache_storage_resize_layers(s->cache_owner,first,keep,layers,e);
    if(r==LIE_OK)r=cache_submit(s,e);
    if(r!=LIE_OK)s->status.phase=LIE_QWEN_STATE_FAILED;
    /* Original _shrink retains idle allocator segments; only _grow empties. */
    return r;
}
lie_status lie_cuda_qwen_state_auxiliary_cache_borrow(lie_cuda_qwen_state *s,uint32_t index,lie_cuda_qwen_layer_state *out,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;
    if(!out || index || !s->dynamic_cache || !s->config.mtp_layers || !s->cache_owner)
        return fail(e,LIE_INVALID,"Auxiliary CUDA cache is not available");
    *out=s->auxiliary_cache;return LIE_OK;
}
lie_status lie_cuda_qwen_state_snapshot(lie_cuda_qwen_state *s,lie_cuda_qwen_state_status *out,lie_error *e) {
    lie_status r=owner(s,1,e);if(r!=LIE_OK)return r;if(!out)return fail(e,LIE_INVALID,"Missing CUDA session snapshot");*out=s->status;return LIE_OK;
}
lie_status lie_cuda_qwen_state_borrow(lie_cuda_qwen_state *s,lie_cuda_qwen_state_view *out,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;if(!out)return fail(e,LIE_INVALID,"Missing CUDA session view");
    *out=(lie_cuda_qwen_state_view){s->stream,span(s,s->layout.position),span(s,s->layout.ids),span(s,s->layout.rope),s->layer,s->ple,
        (const int32_t*)(s->host+2),s->history,s->status.rows,s->status.current,s->config.ple_count?s->config.ngram_size-1:0};return LIE_OK;
}
lie_status lie_cuda_qwen_state_hold(lie_cuda_qwen_state *s,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;
    if(s->status.holds==UINT32_MAX)return fail(e,LIE_RESOURCE_LIMIT,"CUDA session hold counter exhausted");
    ++s->status.holds;return LIE_OK;
}
lie_status lie_cuda_qwen_state_configuration(lie_cuda_qwen_state *s,const lie_qwen_mlx_config **c,const lie_cuda_qwen_state_options **o,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;
    if(!c || !o)return fail(e,LIE_INVALID,"Missing CUDA session configuration output");
    *c=&s->config;*o=&s->options;return LIE_OK;
}
lie_status lie_cuda_qwen_state_release(lie_cuda_qwen_state *s,lie_error *e) {
    lie_status r=owner(s,1,e);if(r!=LIE_OK)return r;
    if(!s->status.holds)return fail(e,LIE_INVALID,"CUDA session has no external hold");
    --s->status.holds;return LIE_OK;
}
lie_status lie_cuda_qwen_state_begin(lie_cuda_qwen_state *s,const int32_t *tokens,uint32_t rows,lie_cuda_qwen_state_ticket *out,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;
    if(!out || !tokens || !rows || rows>s->options.max_rows || rows>s->options.capacity-s->status.position ||
       s->status.phase!=LIE_QWEN_STATE_IDLE || s->status.holds || s->status.generation==UINT64_MAX)return fail(e,LIE_INVALID,"CUDA session cannot begin this window");
    for(unsigned i=0;i<rows;++i)if(tokens[i]<0 || (uint32_t)tokens[i]>=s->config.vocab)return fail(e,LIE_INVALID,"Invalid CUDA session token ID");
    if(s->cache_owner) {
        uint32_t capacity;r=lie_cuda_qwen_state_cache_capacity(s,&capacity,e);if(r!=LIE_OK)return r;
        if(s->status.position+rows>capacity)return fail(e,LIE_RESOURCE_LIMIT,"CUDA window requires prior whole-request cache admission");
    }
    memmove(s->host+2,tokens,(size_t)rows*4);
    if(s->config.ple_count) {
        unsigned n=s->config.ngram_size-1;
        for(unsigned j=0;j<n;++j) { unsigned at=rows+j;s->candidate_history[j]=at<n?s->history[at]:((int32_t*)(s->host+2))[at-n]; }
    }
    s->host[0]=s->status.position;s->host[1]=UINT32_MAX;s->status.rows=rows;s->status.cancelled=0;s->status.numerical_status=UINT32_MAX;
    ++s->status.generation;*out=(lie_cuda_qwen_state_ticket){s,s->status.generation};s->status.phase=LIE_QWEN_STATE_ACTIVE;
    r=result(s,cudaMemcpyAsync(span(s,s->layout.position).data,s->host,4,cudaMemcpyHostToDevice,s->stream),e);if(r!=LIE_OK)return r;
    return result(s,cudaMemcpyAsync(span(s,s->layout.ids).data,s->host+2,(size_t)rows*4,cudaMemcpyHostToDevice,s->stream),e);
}
lie_status lie_cuda_qwen_state_cancel(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;
    if(!ticket(s,t) || s->status.phase==LIE_QWEN_STATE_IDLE)return fail(e,LIE_INVALID,"Inactive CUDA session ticket");
    s->status.cancelled=1;return LIE_OK;
}
lie_status lie_cuda_qwen_state_seal(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,lie_cuda_span status,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;
    if(!ticket(s,t) || s->status.phase!=LIE_QWEN_STATE_ACTIVE || (status.data?status.bytes!=4 || (uintptr_t)status.data%4:status.bytes!=0))return fail(e,LIE_INVALID,"Invalid CUDA session completion");
    r=lie_qwen_cycle_seal(s,status,e);if(r!=LIE_OK)return r;
    if(status.data) { r=result(s,cudaMemcpyAsync(s->host+1,status.data,4,cudaMemcpyDeviceToHost,s->stream),e);if(r!=LIE_OK)return r; }
    else s->status.cancelled=1;
    r=result(s,cudaEventRecord(s->event,s->stream),e);if(r!=LIE_OK)return r;s->status.phase=LIE_QWEN_STATE_SEALED;return LIE_OK;
}
lie_status lie_cuda_qwen_state_poll(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,uint32_t *done,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;
    if(!done || !ticket(s,t) || !(s->status.phase==LIE_QWEN_STATE_SEALED || s->status.phase==LIE_QWEN_STATE_READY || s->status.phase==LIE_QWEN_STATE_COMMITTING))return fail(e,LIE_INVALID,"CUDA session has no sealed completion");
    if(s->status.phase==LIE_QWEN_STATE_COMMITTING)return lie_qwen_cycle_poll(s,done,e);
    if(s->status.phase==LIE_QWEN_STATE_SEALED) {
        cudaError_t ce=cudaEventQuery(s->event);if(ce==cudaErrorNotReady) { *done=0;return LIE_OK; }
        r=result(s,ce,e);if(r!=LIE_OK)return r;
        r=lie_qwen_cycle_poll(s,done,e);if(r!=LIE_OK || !*done)return r;
        s->status.numerical_status=s->host[1];s->status.phase=LIE_QWEN_STATE_READY;
    }
    *done=1;return LIE_OK;
}
lie_status lie_cuda_qwen_state_resolve(lie_cuda_qwen_state *s,lie_cuda_qwen_state_ticket t,uint32_t accept,lie_error *e) {
    lie_status r=owner(s,0,e);if(r!=LIE_OK)return r;
    if(!ticket(s,t) || s->status.phase!=LIE_QWEN_STATE_READY || s->status.holds || accept>1)return fail(e,LIE_INVALID,"CUDA session cannot resolve this window");
    if(accept) {
        if(s->status.cancelled)return fail(e,LIE_CANCELLED,"CUDA session window was cancelled");
        if(s->status.numerical_status)return fail(e,LIE_BACKEND_FAILED,"CUDA session candidate failed numerical validation");
    }
    uint32_t async=0;r=lie_qwen_cycle_resolve(s,accept,&async,e);if(r!=LIE_OK || async)return r;
    if(accept) {
        s->status.position+=s->status.rows;s->status.current^=1u;memcpy(s->history,s->candidate_history,sizeof(s->history));
    }
    s->status.rows=0;s->status.phase=LIE_QWEN_STATE_IDLE;return LIE_OK;
}
lie_status lie_cuda_qwen_state_close(lie_cuda_qwen_state **handle,lie_error *e) {
    if(!handle)return fail(e,LIE_INVALID,"Missing CUDA session handle");
    lie_cuda_qwen_state *s=*handle;if(!s)return LIE_OK;
    lie_status r=owner(s,1,e);if(r!=LIE_OK)return r;
    if(s->status.holds || !(s->status.phase==LIE_QWEN_STATE_IDLE || s->status.phase==LIE_QWEN_STATE_FAILED))return fail(e,LIE_INVALID,"CUDA session still has active consumers");
    s->status.phase=LIE_QWEN_STATE_FAILED;
    if(s->stream) { r=result(s,cudaStreamSynchronize(s->stream),e);if(r!=LIE_OK)return r; }
    r=lie_qwen_cycle_close(s,e);if(r!=LIE_OK)return r;
    if(s->cache_owner) {
        lie_cache_storage_status z;r=lie_cache_storage_snapshot(s->cache_owner,&z,e);if(r!=LIE_OK)return r;
        if(z.phase==LIE_CACHE_STORAGE_INITIALIZING || z.phase==LIE_CACHE_STORAGE_RESIZING) { r=lie_cache_storage_cancel(s->cache_owner,e);if(r!=LIE_OK)return r; }
        r=lie_cache_storage_close(&s->cache_owner,e);if(r!=LIE_OK)return r;
    }
    if(!s->memory) { r=lie_cache_pool_close(&s->cache_pool,e);if(r!=LIE_OK)return r; }
    if(s->arena) { r=s->memory?lie_cuda_memory_retire(s->memory,(lie_cache_buffer){s->arena,s->layout.sizes.device_bytes},e):result(s,cudaFree(s->arena),e);if(r!=LIE_OK)return r;s->arena=NULL; }
    if(s->host) { r=result(s,cudaFreeHost(s->host),e);if(r!=LIE_OK)return r;s->host=NULL; }
    if(s->event) { r=result(s,cudaEventDestroy(s->event),e);if(r!=LIE_OK)return r;s->event=NULL; }
    if(s->memory) { r=lie_cuda_memory_unpin(s->memory,e);if(r!=LIE_OK)return r;s->memory=NULL;s->stream=NULL; }
    else if(s->stream) { r=result(s,cudaStreamDestroy(s->stream),e);if(r!=LIE_OK)return r;s->stream=NULL; }
    free(s);*handle=NULL;return LIE_OK;
}
