/* SPDX-License-Identifier: MIT */
/* Persistent CUDA/HOST storage owner for the Antirez TensorFold AR graph. */
#include "lie/cuda_qwen4exp_graph_storage.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct lie_cuda_qwen4exp_graph_storage {
    pthread_t owner;
    int device;
    lie_cuda_memory *memory;
    lie_cuda_qwen4exp_graph_init_options graph;
    lie_cuda_qwen4exp_graph_storage_sizes sizes;
    lie_cuda_span device_arena,pinned_ple;
    void *stream;
    uint32_t memory_pinned,copy_pending,ready;
};

static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static lie_status cuda_fail(cudaError_t code,lie_error *e) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",cudaGetErrorString(code));
    return LIE_BACKEND_FAILED;
}
static lie_status cuda_ok(cudaError_t code,lie_error *e) {
    return code==cudaSuccess?LIE_OK:cuda_fail(code,e);
}
static int empty_span(lie_cuda_span s) { return !s.data&&!s.bytes; }
static int options_empty(const lie_cuda_qwen4exp_graph_init_options *o) {
    return empty_span(o->h)&&empty_span(o->pss)&&empty_span(o->logits)&&
        empty_span(o->ple_words_host)&&empty_span(o->inverse_frequency)&&
        empty_span(o->tile_control)&&empty_span(o->status_words);
}
static lie_status current_owner(const lie_cuda_qwen4exp_graph_storage *p,
    uint32_t require_ready,lie_error *e) {
    if(!p)return fail(e,LIE_INVALID,"Missing Qwen4Exp graph storage owner");
    if(!pthread_equal(p->owner,pthread_self()))
        return fail(e,LIE_WRONG_OWNER,"Qwen4Exp graph storage belongs to another owner thread");
    if(p->device>=0) {
        int device=-1;lie_status s=cuda_ok(cudaGetDevice(&device),e);if(s!=LIE_OK)return s;
        if(device!=p->device)
            return fail(e,LIE_WRONG_OWNER,"Qwen4Exp graph storage belongs to another CUDA device");
    }
    if(require_ready&&!p->ready)
        return fail(e,LIE_BACKEND_FAILED,"Qwen4Exp graph storage initialization is incomplete");
    return LIE_OK;
}

lie_status lie_cuda_qwen4exp_graph_storage_plan(
    const lie_qwen4exp_gguf *model,
    const lie_cuda_qwen4exp_graph_storage_options *o,
    lie_cuda_qwen4exp_graph_storage_sizes *out,lie_error *e) {
    if(!o||!out||o->abi_version!=LIE_CUDA_QWEN4EXP_GRAPH_STORAGE_ABI||
       o->struct_bytes!=sizeof(*o)||!o->device_budget_bytes||
       !o->pinned_budget_bytes||!options_empty(&o->graph))
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp graph storage admission");
    lie_cuda_qwen4exp_graph_storage_sizes p={0};
    lie_status s=lie_cuda_qwen4exp_graph_init_plan(model,&o->graph,&p.graph,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_graph_storage_layout_make(&p.graph,
        o->device_budget_bytes,o->pinned_budget_bytes,&p.storage,e);
    if(s!=LIE_OK)return s;
    p.metadata_bytes=sizeof(lie_cuda_qwen4exp_graph_storage);
    *out=p;return LIE_OK;
}

lie_status lie_cuda_qwen4exp_graph_storage_create(
    lie_cuda_memory *memory,const lie_qwen4exp_gguf *model,
    const lie_cuda_qwen4exp_graph_storage_options *o,
    lie_cuda_qwen4exp_graph_storage **out,lie_error *e) {
    if(!memory||!out||*out||!o)
        return fail(e,LIE_INVALID,"Invalid Qwen4Exp graph storage creation handle");
    lie_cuda_qwen4exp_graph_storage_sizes sizes;
    lie_status s=lie_cuda_qwen4exp_graph_storage_plan(model,o,&sizes,e);
    if(s!=LIE_OK)return s;
    lie_cuda_qwen4exp_graph_storage *p=calloc(1,sizeof(*p));
    if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate Qwen4Exp graph storage metadata");
    p->owner=pthread_self();p->device=-1;p->memory=memory;p->sizes=sizes;
    p->graph=o->graph;*out=p;

    s=lie_cuda_memory_pin(memory,&p->stream,e);if(s!=LIE_OK)return s;
    p->memory_pinned=1;
    if((o->graph.stream&&o->graph.stream!=p->stream))
        return fail(e,LIE_INVALID,"Qwen4Exp graph storage must use the shared allocator stream");
    s=cuda_ok(cudaGetDevice(&p->device),e);if(s!=LIE_OK)return s;
    if(p->graph.gdn_launch.device!=p->device)
        return fail(e,LIE_INVALID,"Qwen4Exp GDN launch targets a different CUDA device");
    int sms=0;s=cuda_ok(cudaDeviceGetAttribute(&sms,cudaDevAttrMultiProcessorCount,
        p->device),e);if(s!=LIE_OK)return s;
    if(sms<=0||(uint32_t)sms!=p->graph.gdn_launch.sms)
        return fail(e,LIE_INVALID,"Qwen4Exp GDN launch multiprocessor count is stale");
    p->graph.stream=p->stream;

    p->device_arena.bytes=sizes.storage.device_bytes;
    s=lie_cuda_memory_allocate(memory,p->device_arena.bytes,
        &p->device_arena.data,e);if(s!=LIE_OK)return s;
    if(!p->device_arena.data||((uintptr_t)p->device_arena.data%256u))
        return fail(e,LIE_BACKEND_FAILED,"Shared CUDA allocator returned an invalid Qwen4Exp graph arena");
    p->pinned_ple.bytes=sizes.storage.pinned_bytes;
    s=cuda_ok(cudaHostAlloc(&p->pinned_ple.data,(size_t)p->pinned_ple.bytes,
        cudaHostAllocDefault),e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_graph_storage_layout_bind(&sizes.storage,
        p->device_arena,p->pinned_ple,&p->graph,e);if(s!=LIE_OK)return s;

    const lie_qwen4exp_config *config=lie_qwen4exp_gguf_config(model);
    if(!config||config->rope_dimension!=64u)
        return fail(e,LIE_UNSUPPORTED,"Qwen4Exp RoPE dimension differs from its pinned 64-channel profile");
    float frequencies[32];
    for(uint32_t i=0;i<32u;++i) {
        const double exponent=-(double)i/32.0;
        const double value=pow(config->rope_freq_base,exponent);
        frequencies[i]=(float)value;
        if(!isfinite(value)||value<=0.0||!isfinite(frequencies[i])||
           frequencies[i]<=0.f)
            return fail(e,LIE_INVALID,"Qwen4Exp RoPE frequency is not finite and positive");
    }
    p->copy_pending=1;
    s=cuda_ok(cudaMemsetAsync(p->graph.status_words.data,0,
        (size_t)p->graph.status_words.bytes,(cudaStream_t)p->stream),e);
    if(s!=LIE_OK)return s;
    s=cuda_ok(cudaMemcpyAsync(p->graph.inverse_frequency.data,frequencies,
        sizeof(frequencies),cudaMemcpyHostToDevice,(cudaStream_t)p->stream),e);
    if(s!=LIE_OK)return s;
    s=cuda_ok(cudaStreamSynchronize((cudaStream_t)p->stream),e);
    if(s!=LIE_OK)return s;
    p->copy_pending=0;p->ready=1;return LIE_OK;
}

lie_status lie_cuda_qwen4exp_graph_storage_options_get(
    const lie_cuda_qwen4exp_graph_storage *p,
    lie_cuda_qwen4exp_graph_init_options *out,lie_error *e) {
    lie_status s=current_owner(p,1,e);if(s!=LIE_OK)return s;
    if(!out)return fail(e,LIE_INVALID,"Missing Qwen4Exp graph descriptor output");
    *out=p->graph;return LIE_OK;
}

lie_status lie_cuda_qwen4exp_graph_storage_close(
    lie_cuda_qwen4exp_graph_storage **owner,lie_error *e) {
    if(!owner)return fail(e,LIE_INVALID,"Missing Qwen4Exp graph storage close handle");
    lie_cuda_qwen4exp_graph_storage *p=*owner;if(!p)return LIE_OK;
    lie_status s=current_owner(p,0,e);if(s!=LIE_OK)return s;
    if(p->copy_pending) {
        s=cuda_ok(cudaStreamSynchronize((cudaStream_t)p->stream),e);
        if(s!=LIE_OK)return s;
        p->copy_pending=0;
    }
    if(p->pinned_ple.data) {
        s=cuda_ok(cudaFreeHost(p->pinned_ple.data),e);if(s!=LIE_OK)return s;
        p->pinned_ple=(lie_cuda_span){0};
    }
    if(p->device_arena.data) {
        s=lie_cuda_memory_retire(p->memory,
            (lie_cache_buffer){p->device_arena.data,p->device_arena.bytes},e);
        if(s!=LIE_OK)return s;
        p->device_arena=(lie_cuda_span){0};
    }
    if(p->memory_pinned) {
        s=lie_cuda_memory_unpin(p->memory,e);if(s!=LIE_OK)return s;
        p->memory_pinned=0;
    }
    free(p);*owner=NULL;return LIE_OK;
}
