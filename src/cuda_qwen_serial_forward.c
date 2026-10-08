/* SPDX-License-Identifier: MIT */
/* Dedicated serial binding of the original shared forward.compute and
 * forward.commit, TensorFold 17c73e189f5e6a5304cda7ea37f086f9c49b4788.
 * Numerical translations retain their original notices. No MultiDecoder
 * construction, pending-tree ownership, CPU neural arithmetic or host wait. */
#include "cuda_qwen_collective_internal.h"
#include "cuda_qwen_serial_resources_internal.h"
#include <stdio.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *s) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",s);
    return r;
}
static lie_status active(lie_cuda_qwen_collective *p,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    return lie_qwen_serial_resource_active(p->serial_resources,p->serial_ticket,e);
}
lie_status lie_qcol_serial_bind(lie_cuda_qwen_collective *p,lie_cuda_qwen_serial_resources *resources,
    lie_cuda_qwen_serial_resource_ticket ticket,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));TRY(lie_qwen_serial_resource_active(resources,ticket,e));
    if(p->weights!=resources->weights || p->memory!=resources->memory || p->stream!=resources->stream ||
       p->host!=lie_cuda_qwen_weights_catalogue(resources->weights) || p->c!=lie_qwen_model_weights_config(p->host) ||
       p->device!=resources->device || p->cycle_active || p->policy || p->batch[0].rows || p->batch[1].rows ||
       p->batch[0].io_active || p->batch[1].io_active || p->serial_resources)
        return fail(e,LIE_INVALID,"Serial numerical context must own the original State-only path and queue");
    if(!p->c || p->c->ple_count>1 || p->c->heads!=24 || p->c->kv_heads!=2 || p->c->head_dim!=256 ||
       p->c->index_heads!=4 || p->c->index_dim!=128 || p->c->index_ratio!=4 || p->c->index_budget!=2048)
        return fail(e,LIE_UNSUPPORTED,"Unsupported original serial MLX text geometry");
    lie_cuda_qwen_weight_state weights;TRY(lie_cuda_qwen_weights_snapshot(resources->weights,&weights,e));
    if(!weights.ready || weights.failed)return fail(e,LIE_INVALID,"Original serial compute requires resident main-model weights");
    const lie_cuda_qwen_serial_resource_layout *l=&resources->layout;
    p->options.abi_version=LIE_CUDA_QWEN_COLLECTIVE_ABI;p->options.struct_bytes=sizeof(p->options);
    p->options.slots=1;p->options.depth=l->options.depth;p->options.prefill_rows=l->options.prefill_rows;
    p->options.capacity=l->options.capacity;p->options.kv_bits=l->options.kv_bits;
    p->slots=resources->state;p->view=resources->state_view;p->capacities[0]=l->options.capacity;
    for(unsigned role=0;role<LIE_QWB_GROUP_COUNT;++role)p->view.buffers[role]=resources->buffer_views[role];
    p->batch[0].b=resources->buffer_views[LIE_QWB_DECODE];p->batch[1].b=resources->buffer_views[LIE_QWB_PREFILL];
    p->batch[0].serial=p->batch[1].serial=1;
    p->mtp.b=resources->buffer_views[LIE_QWB_DRAFT];p->mtp.mtp=p->mtp.serial=1;
    uint32_t nl=l->state.state.linear_layers;
    uint64_t conv=(uint64_t)3*(2*p->c->key_heads+p->c->value_heads)*128*2;
    for(uint32_t li=0;li<nl;++li)p->windows[0][li]=lie_qcol_slice(p->view.states[0].conv,(uint64_t)li*conv,conv);
    p->windows[0][nl]=p->view.states[0].ple_tail;
    p->serial_resources=resources;p->serial_ticket=ticket;
    p->serial_logits=p->serial_finished=p->serial_committed=0;return LIE_OK;
}
lie_status lie_qcol_serial_begin(lie_cuda_qwen_collective *p,uint32_t prefill,const int32_t *tokens,uint32_t rows,uint32_t logits,lie_error *e) {
    TRY(active(p,e));
    uint32_t again=p->serial_finished && p->serial_committed;
    uintptr_t at=(uintptr_t)tokens;
    if(prefill>1 || logits>1 || !rows || !at || at%_Alignof(int32_t) || (uint64_t)rows*4>UINTPTR_MAX-at || p->cycle_active ||
       (!again && (p->batch[0].rows || p->batch[1].rows || p->serial_finished || p->serial_committed)) ||
       p->batch[0].io_active || p->batch[1].io_active)
        return fail(e,LIE_INVALID,"Original serial compute window is invalid or already active");
    lie_qcol_batch *b=p->batch+prefill;
    if(!b->b.layout || b->b.stream!=p->stream || rows>b->b.layout->options.rows ||
       p->positions[0]>p->capacities[0] || rows>p->capacities[0]-p->positions[0])
        return fail(e,LIE_INVALID,"Original serial compute exceeds its State or buffer capacity");
    /* Constructor/control admission and exact token/PLE stage belong to the
     * enclosing controller. No inference can borrow an absent guard plane. */
    for(unsigned f=0;f<LIE_QCOL_FLAGS;++f)if(!b->flags[f].data || b->flags[f].bytes<(f?(uint64_t)(rows+16)*5*4:4))
        return fail(e,LIE_INVALID,"Original serial compute controls have not been admitted");
    /* A retained serial resource loan may span successive original windows:
     * commit is ordered before the next compute on the same queue. No host
     * completion/event is inserted between original commit and next forward.
     * The controller observes original staging/sampling frontiers before any
     * HOST buffer reuse and retains all actual allocations through final drain. */
    if(again) {
        for(unsigned r=0;r<2;++r) {
            p->batch[r].rows=p->batch[r].count=p->batch[r].ends_count=0;
            p->batch[r].pending_active=p->batch[r].staged=0;
        }
        memset(p->serial_resources->chain_rows,0,sizeof(p->serial_resources->chain_rows));
    }
    b->rows=rows;b->count=1;b->segments[0]=(lie_qcol_segment){0,0,rows,logits};
    b->ends_count=prefill && logits;b->ends[0]=rows-1;
    b->pending_active=b->staged=0;
    p->kept[0]=(int32_t)rows;p->starts[0][0]=0;p->starts[0][1]=(int32_t)rows;
    p->layer=p->linear=p->embedded=p->finished=p->head_rows[0]=p->head_rows[1]=0;
    p->serial_tokens=tokens;p->serial_logits=logits;p->serial_finished=p->serial_committed=0;return LIE_OK;
}
static lie_cuda_window_shift_serial_args shift(lie_cuda_qwen_collective *p,lie_qcol_batch *b,uint32_t keep,uint32_t ple) {
    uint32_t wide=ple?p->c->hidden*p->c->hc_streams:(2*p->c->key_heads+p->c->value_heads)*128;
    uint32_t layers=ple?1:p->view.layout->state.linear_layers,stride=ple?wide:b->b.layout->projection_width;
    lie_cuda_window_shift_serial_args a={.abi_version=1,.struct_bytes=sizeof(a),.layers=layers,.rows=b->rows,
        .max_rows=b->b.layout->options.rows,.keep=keep,.channels=wide,.taps=ple?(p->c->ple_kernel-1)*p->c->ngram_size:3,
        .row_stride=stride,.layer_stride=(uint64_t)b->b.layout->options.rows*stride,.launch=p->shift,.stream=p->stream,
        .old=ple?p->view.states[0].ple_tail:p->view.states[0].conv,
        .new_rows=b->b.tensors[ple?LIE_QWB_PLE_NROW:LIE_QWB_PROJ]};
    return a;
}
static lie_status commit_submit(lie_cuda_qwen_collective *p,lie_qcol_batch *b,uint32_t keep,
    const lie_cuda_window_shift_serial_args *conv,const lie_cuda_window_shift_serial_args *ple,lie_error *e) {
    lie_cuda_span guard=lie_qcol_slice(b->flags[0],0,4);
    if(!b->b.layout->options.prefill) {
        /* Original layer order: replay the accepted prefix only when shorter,
         * then flip that layer's bank. Full-window acceptance skips replay. */
        for(uint32_t layer=0;layer<p->c->layers;++layer)if(p->c->layer_types[layer]==LIE_QWEN_LINEAR) {
            TRY(lie_cuda_qwen_serial_resources_gdn_replay(p->serial_resources,p->serial_ticket,layer,keep,&p->gdn_launch,guard,e));
            uint32_t li=p->view.layout->state.linear_index[layer];p->slots->states[0].cur[li]^=1u;
        }
        if(conv->layers)TRY(lie_cuda_window_shift_serial_guard_enqueue(conv,guard,e));
    }
    if(p->c->ple_count) {
        /* Original concatenate([history,tokens[:keep]])[-history_rows:].
         * Ascending writes never destroy the later old-history source. */
        uint32_t n=p->view.layout->state.history_rows;int64_t *history=p->slots->states[0].history;
        /* MTP absorption may have reused pbuf.ids_host after the main forward.
         * Original ple_last retains the immutable original prompt/window IDs. */
        const int32_t *ids=p->serial_tokens;
        for(uint32_t j=0;j<n;++j) {int64_t at=(int64_t)keep-n+j;history[j]=at>=0?ids[at]:history[n+at];}
        TRY(lie_cuda_window_shift_serial_guard_enqueue(ple,guard,e));
    }
    TRY(lie_qcol_fill(p->view.states[0].pos,p->positions[0]+keep,4,p->stream,e));
    p->positions[0]+=keep;p->kept[0]=(int32_t)keep;p->serial_committed=1;return LIE_OK;
}
lie_status lie_qcol_serial_commit(lie_cuda_qwen_collective *p,uint32_t keep,lie_error *e) {
    TRY(active(p,e));
    uint32_t prompt=p->batch[1].rows!=0;lie_qcol_batch *b=p->batch+prompt;
    if(!p->serial_finished || p->serial_committed || p->layer!=p->c->layers || !b->rows || b->count!=1 ||
       !keep || keep>b->rows || (prompt && keep!=b->rows) || p->positions[0]>p->capacities[0] ||
       keep>p->capacities[0]-p->positions[0] || p->gdn_launch.device!=p->device || p->shift.device!=p->device)
        return fail(e,LIE_INVALID,"Original serial commit requires a finished window and valid accepted prefix");
    if(!prompt)for(uint32_t layer=0;layer<p->c->layers;++layer)if(p->c->layer_types[layer]==LIE_QWEN_LINEAR) {
        uint32_t li=p->view.layout->state.linear_index[layer];
        if(p->serial_resources->chain_rows[layer]!=b->rows || p->view.states[0].cur[li]>1)
            return fail(e,LIE_INVALID,"Original serial commit lacks the complete saved GDN window");
    }
    lie_cuda_span guard=lie_qcol_slice(b->flags[0],0,4);
    lie_cuda_window_shift_serial_args conv=shift(p,b,keep,0),ple=shift(p,b,keep,1);
    /* Preflight every shared State window before any replay/bank/history write.
     * DEVICE contents remain unread on HOST. CUDA errors retain all loans. */
    if(!prompt && conv.layers)TRY(lie_cuda_window_shift_serial_guard_validate(&conv,guard,e));
    if(p->c->ple_count) {
        if(!p->serial_tokens)
            return fail(e,LIE_INVALID,"Original serial accepted token history loan is unavailable");
        TRY(lie_cuda_window_shift_serial_guard_validate(&ple,guard,e));
    }
    lie_status r=commit_submit(p,b,keep,&conv,&ple,e);
    if(r!=LIE_OK) {p->phase=LIE_QCOL_FAILED;p->serial_resources->failed=1;}
    /* Success is queued State/history metadata, never GPU completion evidence.
     * The dedicated reactive controller still owns every consumer retirement. */
    return r;
}
