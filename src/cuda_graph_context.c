/* SPDX-License-Identifier: MIT */
/* C17 graph context/control: TensorFold17c73e189f5 Graphs._capture and
 * PyTorch9186a08b2c graphs.py/CUDAGraph.cpp native lifecycle. Official BSD-3
 * references/notices: third_party/pytorch-9186a08b2c-graphs. No Torch types. */
#include "cuda_graph_context_internal.h"
#include "cuda_memory_internal.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static lie_status result(lie_cuda_graph_context *g,cudaError_t code,lie_error *e) {
    if(code==cudaSuccess)return LIE_OK;
    g->failed=1;
    return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(code));
}
static lie_status check(lie_cuda_graph_context *g,uint32_t allow_failed,lie_error *e) {
    if(!g || !g->memory)return fail(e,LIE_INVALID,"Missing original graph context");
    lie_cuda_memory *m=g->memory;
    if(!pthread_equal(m->owner,pthread_self()))return fail(e,LIE_WRONG_OWNER,"Graph context belongs to another thread");
    int device;lie_status s=result(g,cudaGetDevice(&device),e);if(s!=LIE_OK)return s;
    if(device!=m->device)return fail(e,LIE_WRONG_OWNER,"Graph context belongs to another device");
    if(!allow_failed && (g->failed || m->failed))return fail(e,LIE_BACKEND_FAILED,"Original graph context is poisoned");
    return LIE_OK;
}
static lie_status barrier(lie_cuda_graph_context *g,lie_error *e) {
    if(g->barriers==UINT64_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original graph barrier counter exhausted");
    lie_status s=result(g,cudaDeviceSynchronize(),e);if(s==LIE_OK)++g->barriers;return s;
}
lie_status lie_cuda_graph_context_create(lie_cuda_memory *m,uint64_t budget,lie_cuda_graph_context **out,lie_error *e) {
    if(!m || !out || *out || budget<sizeof(lie_cuda_graph_context) || !m->events)
        return fail(e,LIE_INVALID,"Original graph context requires admitted queued memory metadata");
    lie_cuda_memory_status state;lie_status s=lie_cuda_memory_snapshot(m,&state,e);if(s!=LIE_OK)return s;
    if(state.failed || m->capture_active || atomic_load(&m->upload_pins))
        return fail(e,LIE_INVALID,"Original graph context requires retired uploads and idle healthy memory");
    if(m->graph_contexts==UINT32_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original graph context count exhausted");
    lie_cuda_graph_context *g=calloc(1,sizeof(*g));if(!g)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original graph context");
    g->memory=m;g->failed=1;*out=g;
    void *queue=NULL;s=lie_cuda_memory_pin(m,&queue,e);if(s!=LIE_OK)return s;g->pinned=1;
    s=lie_cache_pool_private_open(m->pool,&g->pool,e);if(s!=LIE_OK)return s;
    ++m->graph_contexts;g->registered=1;g->failed=0;return LIE_OK;
}
lie_status lie_cuda_graph_capture_begin(lie_cuda_graph_context *g,lie_cuda_graph_capture *q,void **stream,lie_error *e) {
    lie_status s=check(g,0,e);if(s!=LIE_OK)return s;lie_cuda_memory *m=g->memory;
    if(!q || !stream || q->owner || q->graph || q->executable || q->pool_reference || q->capture_open || q->ended || q->finished || q->nodes ||
       g->active || m->capture_active || atomic_load(&m->upload_pins))
        return fail(e,LIE_INVALID,"Original graph capture requires a fresh record and exclusive retired uploads");
    if(g->references==UINT32_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original graph references exhausted");
    s=barrier(g,e);if(s!=LIE_OK)return s;
    /* C17 owners have no Python reference cycles/GC destructor re-entry.
     * Every graph remains explicitly retained until checked destruction. */
    if(!m->capture) {
        cudaStream_t capture=NULL;s=result(g,cudaStreamCreateWithFlags(&capture,cudaStreamNonBlocking),e);
        m->capture=capture;if(s!=LIE_OK)return s;
    }
    s=barrier(g,e);if(s!=LIE_OK)return s;
    s=lie_cuda_memory_empty(m,e);if(s!=LIE_OK) {g->failed=1;return s;}
    s=lie_cache_pool_private_begin(m->pool,g->pool,(uintptr_t)m->capture,e);if(s!=LIE_OK)return s;
    q->owner=g;q->pool_reference=1;++g->references;g->active=q;
    g->active_stream=m->capture;
    m->capture_active=1;q->capture_open=1;*stream=m->capture;
    return result(g,cudaStreamBeginCapture((cudaStream_t)m->capture,cudaStreamCaptureModeThreadLocal),e);
}
lie_status lie_cuda_graph_capture_begin_ordered(lie_cuda_graph_context *g,
    lie_cuda_graph_capture *q,void **stream,lie_error *e) {
    lie_status s=check(g,0,e);if(s!=LIE_OK)return s;lie_cuda_memory *m=g->memory;
    if(!q||!stream||q->owner||q->graph||q->executable||q->pool_reference||
       q->capture_open||q->ended||q->finished||q->nodes||g->active||
       m->capture_active||atomic_load(&m->upload_pins))
        return fail(e,LIE_INVALID,"Ordered graph capture requires a fresh record and retired uploads");
    if(g->references==UINT32_MAX)
        return fail(e,LIE_RESOURCE_LIMIT,"Original graph references exhausted");
    /* Static decode bodies borrow admitted scratch/state and perform no memory
     * allocation. Capturing on the compute queue preserves prior work order
     * without synchronizing the device or moving PLE/compute overlap to a
     * second stream. */
    q->owner=g;++g->references;g->active=q;g->active_stream=m->stream;
    m->capture_active=1;q->capture_open=1;*stream=m->stream;
    return result(g,cudaStreamBeginCapture((cudaStream_t)m->stream,
        cudaStreamCaptureModeThreadLocal),e);
}
lie_status lie_cuda_graph_capture_end(lie_cuda_graph_context *g,lie_cuda_graph_capture *q,lie_error *e) {
    lie_status s=check(g,1,e);if(s!=LIE_OK)return s;
    if(!q || q->owner!=g || g->active!=q || !q->capture_open || q->graph || q->executable)
        return fail(e,LIE_INVALID,"Original graph end requires its active capture record");
    cudaGraph_t graph=NULL;cudaError_t code=cudaStreamEndCapture((cudaStream_t)g->active_stream,&graph);q->graph=graph;
    if(code!=cudaSuccess)return result(g,code,e);
    q->capture_open=0;g->memory->capture_active=0;
    if(q->pool_reference) {
        s=lie_cache_pool_private_end(g->memory->pool,g->pool,e);
        if(s!=LIE_OK) {g->failed=1;return s;}
    }
    g->active=NULL;g->active_stream=NULL;
    if(!graph) {g->failed=1;return fail(e,LIE_BACKEND_FAILED,"Original capture returned no graph");}
    size_t nodes=0;s=result(g,cudaGraphGetNodes(graph,NULL,&nodes),e);if(s!=LIE_OK)return s;q->nodes=nodes;
    cudaGraphExec_t executable=NULL;
    code=cudaGraphInstantiateWithFlags(&executable,graph,cudaGraphInstantiateFlagAutoFreeOnLaunch|cudaGraphInstantiateFlagUseNodePriority);
    q->executable=executable;s=result(g,code,e);if(s!=LIE_OK)return s;
    if(!executable) {g->failed=1;return fail(e,LIE_BACKEND_FAILED,"Original capture returned no graph executable");}
    s=result(g,cudaGraphDestroy(graph),e);if(s!=LIE_OK)return s;q->graph=NULL;
    q->ended=1;return LIE_OK;
}
lie_status lie_cuda_graph_capture_finish(lie_cuda_graph_context *g,lie_cuda_graph_capture *q,lie_error *e) {
    lie_status s=check(g,0,e);if(s!=LIE_OK)return s;
    if(!q || q->owner!=g || !q->ended || q->finished || !q->executable || g->active)
        return fail(e,LIE_INVALID,"Original post-capture barrier requires a complete graph");
    if(g->captures==UINT64_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original graph capture counter exhausted");
    if(q->pool_reference)s=barrier(g,e);
    if(s==LIE_OK) {++g->captures;q->finished=1;}return s;
}
lie_status lie_cuda_graph_capture_launch(lie_cuda_graph_context *g,lie_cuda_graph_capture *q,void *stream,lie_error *e) {
    lie_status s=check(g,0,e);if(s!=LIE_OK)return s;
    if(!q || q->owner!=g || !q->ended || !q->finished || !q->executable || !stream || stream!=g->memory->stream || g->active)
        return fail(e,LIE_INVALID,"Original graph replay requires its completed graph and compute queue");
    if(g->replays==UINT64_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original graph replay counter exhausted");
    s=result(g,cudaGraphLaunch((cudaGraphExec_t)q->executable,(cudaStream_t)stream),e);if(s==LIE_OK)++g->replays;return s;
}
lie_status lie_cuda_graph_context_abort(lie_cuda_graph_context *g,lie_error *e) {
    lie_status s=check(g,1,e);if(s!=LIE_OK)return s;lie_cuda_graph_capture *q=g->active;if(!q)return LIE_OK;
    enum cudaStreamCaptureStatus state;s=result(g,cudaStreamIsCapturing((cudaStream_t)g->active_stream,&state),e);if(s!=LIE_OK)return s;
    if(state!=cudaStreamCaptureStatusNone) {
        cudaGraph_t graph=NULL;cudaError_t code=cudaStreamEndCapture((cudaStream_t)g->active_stream,&graph);
        if(graph) {if(q->graph)return fail(e,LIE_BACKEND_FAILED,"Original graph abort retains another graph");q->graph=graph;}
        s=result(g,code,e);if(s!=LIE_OK)return s;
    }
    q->capture_open=0;g->memory->capture_active=0;
    if(q->pool_reference) {
        s=lie_cache_pool_private_end(g->memory->pool,g->pool,e);if(s!=LIE_OK)return s;
    }
    g->active=NULL;g->active_stream=NULL;return LIE_OK;
}
lie_status lie_cuda_graph_capture_close(lie_cuda_graph_context *g,lie_cuda_graph_capture *q,lie_error *e) {
    lie_status s=check(g,1,e);if(s!=LIE_OK)return s;
    if(!q || (q->owner && q->owner!=g) || q->capture_open || g->active)
        return fail(e,LIE_INVALID,"Original graph destruction retains an active capture");
    if(q->executable) {s=result(g,cudaGraphExecDestroy((cudaGraphExec_t)q->executable),e);if(s!=LIE_OK)return s;q->executable=NULL;}
    if(q->graph) {s=result(g,cudaGraphDestroy((cudaGraph_t)q->graph),e);if(s!=LIE_OK)return s;q->graph=NULL;}
    if(q->pool_reference) {
        s=lie_cache_pool_private_release(g->memory->pool,g->pool,e);if(s!=LIE_OK)return s;
        q->pool_reference=0;
    }
    if(q->owner){if(!g->references)return fail(e,LIE_BACKEND_FAILED,"Original graph reference count underflow");--g->references;}
    *q=(lie_cuda_graph_capture){0};return LIE_OK;
}
lie_status lie_cuda_graph_context_snapshot(lie_cuda_graph_context *g,lie_cuda_graph_context_state *out,lie_error *e) {
    lie_status s=check(g,1,e);if(s!=LIE_OK)return s;if(!out)return fail(e,LIE_INVALID,"Missing original graph context snapshot");
    lie_cuda_graph_context_state state={.capture_open=g->active!=NULL,.failed=g->failed,.references=g->references,
        .barriers=g->barriers,.captures=g->captures,.replays=g->replays,.metadata_bytes=sizeof(*g)};
    s=lie_cache_pool_private_snapshot(g->memory->pool,&state.allocator,e);if(s!=LIE_OK)return s;*out=state;return LIE_OK;
}
lie_status lie_cuda_graph_context_close(lie_cuda_graph_context **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing original graph context handle");
    lie_cuda_graph_context *g=*out;if(!g)return LIE_OK;
    lie_status s=check(g,1,e);if(s!=LIE_OK)return s;if(g->active || g->references)return fail(e,LIE_INVALID,"Original graph context retains captures");
    if(g->pool.owner) {s=lie_cache_pool_private_close(g->memory->pool,&g->pool,e);if(s!=LIE_OK)return s;}
    if(g->registered) {--g->memory->graph_contexts;g->registered=0;}
    if(g->pinned) {s=lie_cuda_memory_unpin(g->memory,e);if(s!=LIE_OK)return s;g->pinned=0;}
    free(g);*out=NULL;return LIE_OK;
}
lie_status lie_cuda_graph_context_synchronize(lie_cuda_graph_context *g,lie_error *e) {
    lie_status s=check(g,0,e);if(s!=LIE_OK)return s;
    if(g->active || g->memory->capture_active)return fail(e,LIE_INVALID,"Original graph barrier cannot enter an open capture");
    return barrier(g,e);
}
