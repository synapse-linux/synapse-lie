/* SPDX-License-Identifier: MIT */
/* TensorFold v0.6.1 Graphs key/order translated into the shared C17 owner.
 * Original attributed numerical operators and immutable vendor bytes remain
 * unchanged. No allocator/model arithmetic or staging belongs in capture. */
#include "cuda_qwen_serial_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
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
    if(q->capture.owner || q->capture.graph || q->capture.executable) {
        if(!q->capture.executable || !q->capture.finished || q->rows!=b->rows || q->parity!=parity || q->context!=*context || q->mtp!=mtp)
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
    TRY(lie_cuda_graph_capture_launch(g->runtime,&q->capture,c->stream,e));++g->replays;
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
    void *compute_queue=c->stream,*capture_queue=NULL;
    lie_status r=lie_cuda_graph_capture_begin(g->runtime,&q->capture,&capture_queue,e);
    g->capture_open=q->capture.capture_open;
    if(r!=LIE_OK) {g->phase=LIE_QGRAPH_FAILED;return r;}
    c->stream=capture_queue;p->resources->capture_stream=capture_queue;
    for(uint32_t role=0;role<2;++role)if(c->batch[role].b.layout)c->batch[role].b.stream=capture_queue;
    if(c->mtp.b.layout)c->mtp.b.stream=capture_queue;
    for(uint32_t role=0;role<LIE_QWB_GROUP_COUNT;++role)if(c->view.buffers[role].layout)c->view.buffers[role].stream=capture_queue;
    /* A capture stays inside this owner call, never across reactor dispatch.
     * Native static compute adds no stage, sampling or commit inside it. */
    uint32_t ready=0;r=LIE_OK;
    do {r=compute_step(p,q->mtp,&ready,e);} while(r==LIE_OK && !ready);
    lie_error body_error={0};if(r!=LIE_OK && e)body_error=*e;
    lie_status ended=lie_cuda_graph_capture_end(g->runtime,&q->capture,e);
    c->stream=compute_queue;p->resources->capture_stream=NULL;
    for(uint32_t role=0;role<2;++role)if(c->batch[role].b.layout)c->batch[role].b.stream=compute_queue;
    if(c->mtp.b.layout)c->mtp.b.stream=compute_queue;
    for(uint32_t role=0;role<LIE_QWB_GROUP_COUNT;++role)if(c->view.buffers[role].layout)c->view.buffers[role].stream=compute_queue;
    g->capture_open=q->capture.capture_open || ended!=LIE_OK;
    if(r!=LIE_OK) {if(e)*e=body_error;g->phase=LIE_QGRAPH_FAILED;return r;}
    if(ended!=LIE_OK) {g->phase=LIE_QGRAPH_FAILED;return ended;}
    TRY(lie_cuda_graph_capture_finish(g->runtime,&q->capture,e));
    ++g->captures;
    /* Original outer/context barriers, shared private pool and post-capture
     * barrier are owned by the runtime. Replay returns to the compute queue. */
    return replay(p,q,e);
}
lie_status lie_qser_graph_step(lie_cuda_qwen_serial *p,uint32_t mtp,uint32_t *ready,lie_error *e) {
    *ready=0;lie_qser_graphs *g=p->graphs;
    lie_qser_graph_entry *q=NULL;uint32_t context=0;TRY(key(p,mtp,&q,&context,e));
    if(g->phase==LIE_QGRAPH_FAILED)return fail(e,LIE_BACKEND_FAILED,"Original serial graph cache is poisoned");
    if(g->phase==LIE_QGRAPH_IDLE) {
        if(q->capture.executable) {TRY(replay(p,q,e));*ready=1;return LIE_OK;}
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
    if(g->runtime)TRY(lie_cuda_graph_context_abort(g->runtime,e));
    g->capture_open=0;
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
        if(g->runtime)TRY(lie_cuda_graph_capture_close(g->runtime,&q->capture,e));
    }
    TRY(lie_cuda_graph_context_close(&g->runtime,e));
    free(g->entries);free(g);p->graphs=NULL;return LIE_OK;
}
