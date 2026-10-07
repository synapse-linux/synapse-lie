/* SPDX-License-Identifier: MIT */
/* TensorFold v0.6.1 Graphs key/order translated into the shared C17 owner.
 * Original attributed numerical operators and immutable vendor bytes remain
 * unchanged. No allocator/model arithmetic or staging belongs in capture. */
#include "cuda_qwen_serial_internal.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static lie_status result(cudaError_t r,lie_error *e) {return r==cudaSuccess?LIE_OK:fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(r));}
static lie_status key(lie_cuda_qwen_serial *p,uint32_t mtp,lie_qser_graph_entry **out,uint32_t *context,lie_error *e) {
    lie_qser_graphs *g=p->graphs;lie_cuda_qwen_collective *c=&p->compute;
    lie_qcol_batch *b=mtp?&c->mtp:c->batch;
    if(!g || !g->entries || mtp>1 || (mtp && !g->layout.has_mtp) || !p->resource_borrowed ||
       !b->b.layout || !b->serial || b->b.layout->options.prefill || b->b.stream!=c->stream ||
       !b->staged || !b->rows || b->rows>g->layout.max_rows || b->count!=1 ||
       b->segments[0].slot || b->segments[0].at || b->segments[0].rows!=b->rows ||
       (!mtp && (p->role || !p->logits || c->batch[1].rows)))
        return fail(e,LIE_INVALID,"Original serial graph requires the staged dedicated decode or MTP window");
    TRY(lie_qwen_serial_resource_active(p->resources,p->resource_ticket,e));
    uint32_t first=mtp?lie_qcol_mtp_first(c,b,0):c->positions[0];
    if(first>g->layout.capacity || b->rows>g->layout.capacity-first)
        return fail(e,LIE_INVALID,"Original serial graph exceeds its retained State capacity");
    TRY(lie_cuda_qwen_serial_graph_bucket(g->layout.capacity,first+b->rows,context,e));
    uint32_t parity=0,n=p->resources->layout.state.state.linear_layers;
    if(!mtp && n) {
        parity=p->resources->state->states[0].cur[0];
        if(parity>1)return fail(e,LIE_INVALID,"Original serial graph has an invalid recurrent bank");
        for(uint32_t i=1;i<n;++i)if(p->resources->state->states[0].cur[i]!=parity)
            return fail(e,LIE_INVALID,"Original serial graph requires the original uniform recurrent-bank parity");
    }
    uint32_t bucket=0;for(uint64_t bound=8192;bound<*context;bound*=2)++bucket;
    uint64_t index=((uint64_t)(mtp?2:parity)*g->layout.buckets+bucket)*g->layout.max_rows+b->rows-1;
    if(index>=g->layout.entries)return fail(e,LIE_BACKEND_FAILED,"Original serial graph key differs from its admitted table");
    lie_qser_graph_entry *q=g->entries+index;
    if(q->graph || q->executable) {
        if(!q->graph || !q->executable || q->rows!=b->rows || q->parity!=parity || q->context!=*context || q->mtp!=mtp)
            return fail(e,LIE_BACKEND_FAILED,"Original serial graph retains an incomplete or different key");
    } else *q=(lie_qser_graph_entry){.rows=b->rows,.parity=parity,.context=*context,.mtp=mtp};
    *out=q;return LIE_OK;
}
static void main_reset(lie_cuda_qwen_serial *p) {
    lie_cuda_qwen_collective *c=&p->compute;
    c->layer=c->linear=c->embedded=c->finished=c->head_rows[0]=c->head_rows[1]=0;
    c->serial_finished=c->serial_committed=0;
    for(unsigned i=0;i<2;++i) {c->batch[i].pending_active=0;c->batch[i].pending=(lie_cuda_hc_writeback_args){0};}
    /* Warm and capture build the same saved operands repeatedly; original
     * State cur/conv/history/pos remain unchanged until the caller's commit. */
    memset(p->resources->chain_rows,0,sizeof(p->resources->chain_rows));
}
static lie_status compute_step(lie_cuda_qwen_serial *p,uint32_t mtp,uint32_t *ready,lie_error *e) {
    lie_cuda_qwen_collective *c=&p->compute;*ready=0;
    if(mtp) {TRY(lie_qcol_mtp_compute(c,&c->mtp,1,1,e));*ready=1;return LIE_OK;}
    if(!c->embedded) {TRY(lie_qcol_embed(c,e));c->embedded=1;return LIE_OK;}
    if(c->layer<c->c->layers)return lie_qcol_layer(c,e);
    TRY(lie_qcol_finish(c,e));*ready=1;return LIE_OK;
}
static lie_status replay(lie_cuda_qwen_serial *p,lie_qser_graph_entry *q,lie_error *e) {
    lie_qser_graphs *g=p->graphs;lie_cuda_qwen_collective *c=&p->compute;
    if(g->replays==UINT64_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original serial graph replay counter exhausted");
    TRY(result(cudaGraphLaunch((cudaGraphExec_t)q->executable,c->stream),e));++g->replays;
    if(!q->mtp) {
        /* Captured kernels do not execute their C17 launch bookkeeping again.
         * Publish only submitted saved-window eligibility, not GPU completion. */
        memset(p->resources->chain_rows,0,sizeof(p->resources->chain_rows));
        for(uint32_t layer=0;layer<c->c->layers;++layer)if(c->c->layer_types[layer]==LIE_QWEN_LINEAR)
            p->resources->chain_rows[layer]=q->rows;
        c->layer=c->c->layers;c->linear=p->resources->layout.state.state.linear_layers;c->embedded=1;
        c->head_rows[0]=q->rows;c->head_rows[1]=0;c->serial_finished=1;c->serial_committed=0;
        c->batch[0].pending_active=0;c->batch[0].pending=(lie_cuda_hc_writeback_args){0};
    } else {c->mtp.pending_active=0;c->mtp.pending=(lie_cuda_hc_writeback_args){0};}
    c->serial_graph_context=0;g->phase=LIE_QGRAPH_IDLE;g->active=NULL;return LIE_OK;
}
static lie_status capture(lie_cuda_qwen_serial *p,lie_error *e) {
    lie_qser_graphs *g=p->graphs;lie_qser_graph_entry *q=g->active;lie_cuda_qwen_collective *c=&p->compute;
    if(g->captures==UINT64_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original serial graph capture counter exhausted");
    if(!q->mtp)main_reset(p);else {c->mtp.pending_active=0;c->mtp.pending=(lie_cuda_hc_writeback_args){0};}
    c->serial_graph_context=q->context;g->phase=LIE_QGRAPH_CAPTURING;
    TRY(result(cudaStreamBeginCapture(c->stream,cudaStreamCaptureModeThreadLocal),e));g->capture_open=1;
    /* A capture stays inside this owner call, never across reactor dispatch.
     * No event, callback, allocation, stage, sampling or commit is captured. */
    uint32_t ready=0;lie_status r=LIE_OK;
    do {r=compute_step(p,q->mtp,&ready,e);} while(r==LIE_OK && !ready);
    cudaGraph_t graph=NULL;cudaError_t ce=cudaStreamEndCapture(c->stream,&graph);
    q->graph=graph;
    if(ce==cudaSuccess)g->capture_open=0;
    if(r!=LIE_OK) {g->phase=LIE_QGRAPH_FAILED;return r;}
    TRY(result(ce,e));
    if(!graph)return fail(e,LIE_BACKEND_FAILED,"Original serial capture returned no CUDA graph");
    cudaGraphExec_t executable=NULL;ce=cudaGraphInstantiateWithFlags(&executable,graph,0);q->executable=executable;
    TRY(result(ce,e));
    if(!executable)return fail(e,LIE_BACKEND_FAILED,"Original serial capture returned no CUDA graph executable");
    ++g->captures;
    /* The eager warmup was actually retired before capture. Capture records
     * operators without executing them; retained static tensors need no new
     * post-capture GPU wait before same-queue replay. SDK queue-scope identity
     * with Torch's global barriers/pool remains a qualification requirement. */
    return replay(p,q,e);
}
lie_status lie_qser_graph_step(lie_cuda_qwen_serial *p,uint32_t mtp,uint32_t *ready,lie_error *e) {
    *ready=0;lie_qser_graphs *g=p->graphs;
    lie_qser_graph_entry *q=NULL;uint32_t context=0;TRY(key(p,mtp,&q,&context,e));
    if(g->phase==LIE_QGRAPH_FAILED)return fail(e,LIE_BACKEND_FAILED,"Original serial graph cache is poisoned");
    if(g->phase==LIE_QGRAPH_IDLE) {
        if(q->executable) {TRY(replay(p,q,e));*ready=1;return LIE_OK;}
        if(g->eager_warmups==UINT64_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original serial graph eager-warmup counter exhausted");
        g->active=q;g->phase=LIE_QGRAPH_WARMING;p->compute.serial_graph_context=context;
        if(!mtp)main_reset(p);
    }
    if(g->active!=q || q->mtp!=mtp || q->context!=context)
        return fail(e,LIE_INVALID,"Another original serial graph key retains the shared compute queue");
    if(g->phase==LIE_QGRAPH_WARMING) {
        uint32_t done=0;TRY(compute_step(p,mtp,&done,e));if(!done)return LIE_OK;
        ++g->eager_warmups;
        lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(p->compute.completion,&cs,e));
        if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original graph eager warmup requires the idle shared completion");
        g->frontier_owned=1;
        TRY(lie_cuda_completion_arm(p->compute.completion,&g->frontier,e));g->phase=LIE_QGRAPH_WAITING;return LIE_OK;
    }
    if(g->phase!=LIE_QGRAPH_WAITING)return fail(e,LIE_INVALID,"Original serial graph capture phase is invalid");
    uint32_t done=0;TRY(lie_cuda_completion_observe(p->compute.completion,g->frontier,&done,e));if(!done)return LIE_OK;
    TRY(lie_cuda_completion_retire(p->compute.completion,g->frontier,e));g->frontier_owned=0;
    TRY(capture(p,e));*ready=1;return LIE_OK;
}
lie_status lie_qser_graph_abort(lie_cuda_qwen_serial *p,lie_error *e) {
    lie_qser_graphs *g=p->graphs;if(!g)return LIE_OK;
    if(g->capture_open) {
        cudaStreamCaptureStatus state;TRY(result(cudaStreamIsCapturing(p->compute.stream,&state),e));
        if(state!=cudaStreamCaptureStatusNone) {
            cudaGraph_t graph=NULL;cudaError_t ce=cudaStreamEndCapture(p->compute.stream,&graph);
            if(graph) {
                if(!g->active || g->active->graph)return fail(e,LIE_BACKEND_FAILED,"Original serial capture teardown cannot retain another graph");
                g->active->graph=graph;
            }
            /* Invalidated capture may still have ended. Retain the owner and
             * re-query on retry before any synchronize/destruction/free. */
            TRY(result(ce,e));
        }
        g->capture_open=0;
    }
    if(g->frontier_owned) {
        lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(p->compute.completion,&cs,e));
        if(cs.phase!=LIE_CUDA_COMPLETION_FAILED) {
            if(g->frontier.owner!=p->compute.completion || cs.generation!=g->frontier.generation)
                return fail(e,LIE_INVALID,"Original serial graph teardown refuses a different completion owner");
            if(cs.phase!=LIE_CUDA_COMPLETION_IDLE) {
                uint32_t done=0;TRY(lie_cuda_completion_observe(p->compute.completion,g->frontier,&done,e));
                if(!done)return fail(e,LIE_INVALID,"Original serial graph teardown retains a live eager-warmup frontier");
                TRY(lie_cuda_completion_retire(p->compute.completion,g->frontier,e));
            }
        }
        g->frontier_owned=0;
    }
    p->compute.serial_graph_context=0;return LIE_OK;
}
lie_status lie_qser_graph_close(lie_cuda_qwen_serial *p,lie_error *e) {
    lie_qser_graphs *g=p->graphs;if(!g)return LIE_OK;
    if(!p->drained || g->capture_open || g->frontier_owned)
        return fail(e,LIE_INVALID,"Original serial graph cache retains queued numerical or capture consumers");
    if(g->entries)for(uint32_t i=0;i<g->layout.entries;++i) {
        lie_qser_graph_entry *q=g->entries+i;
        if(q->executable) {TRY(result(cudaGraphExecDestroy((cudaGraphExec_t)q->executable),e));q->executable=NULL;}
        if(q->graph) {TRY(result(cudaGraphDestroy((cudaGraph_t)q->graph),e));q->graph=NULL;}
    }
    free(g->entries);free(g);p->graphs=NULL;return LIE_OK;
}
