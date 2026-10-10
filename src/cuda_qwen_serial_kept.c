/* SPDX-License-Identifier: MIT */
/* Original TensorFold State.snapshot/restore/copy_prefix and cut_snapshot,
 * bound to the independent serial State. Numerical bodies retain provenance. */
#include "cuda_qwen_serial_internal.h"
#include "lie/cuda_qwen_cache_prefix.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static lie_status result(cudaError_t r,lie_error *e) {return r==cudaSuccess?LIE_OK:fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(r));}
static lie_cuda_qwen_serial *family(lie_cuda_qwen_serial *p) {return p->parent?p->parent:p;}
static lie_cuda_span guard(lie_cuda_qwen_serial *p) {return lie_qcol_slice(p->compute.batch[0].flags[0],0,4);}
static int overlap(const void *a,uint64_t n,const void *b,uint64_t m) {
    if(!a || !b || !n || !m)return 0;
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;
    return x<=y?y-x<n:x-y<m;
}
static lie_status copy(lie_cuda_qwen_serial *p,lie_cuda_span dst,lie_cuda_span src,uint64_t bytes,lie_error *e) {
    if(!bytes)return LIE_OK;
    if(!dst.data || !src.data || bytes>dst.bytes || bytes>src.bytes)return fail(e,LIE_INVALID,"Original serial State copy exceeds its admitted extent");
    p->drained=0;return result(cudaMemcpyAsync(dst.data,src.data,(size_t)bytes,cudaMemcpyDeviceToDevice,p->compute.stream),e);
}
static lie_status clone(lie_cuda_qwen_serial *p,lie_cuda_span src,lie_cuda_span *dst,lie_error *e) {
    if(!src.bytes)return LIE_OK;
    TRY(lie_qcol_allocate(&p->compute,src.bytes,dst,e));
    return copy(p,*dst,src,src.bytes,e);
}
static lie_status checked(lie_cuda_qwen_serial_kept *s,uint32_t failed,lie_error *e) {
    if(!s || !s->owner)return fail(e,LIE_INVALID,"Missing original serial kept-State owner");
    TRY(lie_qser_owner(s->owner,failed,e));
    lie_cuda_qwen_serial_kept *at=s->owner->kept;while(at && at!=s)at=at->next;
    if(!at)return fail(e,LIE_INVALID,"Original serial kept-State handle is not retained by its parent");
    if(!failed && s->closing)return fail(e,LIE_BACKEND_FAILED,"Original serial kept-State cleanup is unfinished");
    return LIE_OK;
}
static lie_status current(lie_cuda_qwen_serial_kept *s,lie_error *e) {
    TRY(checked(s,0,e));lie_cuda_qwen_serial *p=s->owner;
    if(p->active_kept!=s || p->compute.checkpoints[0]!=&s->value || s->generation!=p->generation ||
       !p->resource_borrowed || p->warm_active || p->mtp_phase!=LIE_QSER_MTP_IDLE || !p->role)
        return fail(e,LIE_INVALID,"Original serial kept point has no current prefill window");
    return lie_qwen_serial_resource_active(p->resources,p->resource_ticket,e);
}
lie_status lie_cuda_qwen_serial_kept_begin(lie_cuda_qwen_serial *p,lie_cuda_qwen_serial_ticket t,
    uint32_t point,uint32_t use_mtp,lie_cuda_qwen_serial_kept **out,lie_error *e) {
    TRY(lie_qser_owner(p,0,e));
    if(!lie_qser_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_kept *)) || *out || t.owner!=p || !t.generation ||
       t.generation!=p->generation || p->active_kept || p->compute.checkpoints[0] || p->kept_count==UINT32_MAX ||
       p->warm_active || p->mtp_phase!=LIE_QSER_MTP_IDLE || p->output_borrowed || !p->resource_borrowed || !p->role ||
       (p->phase!=LIE_QSER_STAGE && p->phase!=LIE_QSER_PLE && p->phase!=LIE_QSER_RUNNABLE) ||
       p->compute.embedded || p->compute.layer || !point || point>p->rows || use_mtp>1 ||
       (use_mtp && (p->parent || !p->mtp_tokens || !lie_cuda_qwen_weights_mtp(p->compute.weights) || p->compute.mtp_drafted[0])))
        return fail(e,LIE_INVALID,"Original serial kept point must precede the admitted prompt's numerical forward");
    TRY(lie_qwen_serial_resource_active(p->resources,p->resource_ticket,e));
    lie_cuda_qwen_serial_kept_sizes sizes;
    TRY(lie_cuda_qwen_serial_kept_plan(p->compute.host,&p->options,p->parent!=NULL,use_mtp,&sizes,e));
    uint64_t mtp=(uint64_t)p->compute.mtp_positions[0]+(use_mtp?point-1:0);
    lie_cuda_qwen_serial_resources *base=family(p)->resources;
    if(mtp>p->options.resources.capacity || sizes.device_bytes>base->layout.options.device_budget_bytes-base->reserved_device ||
       sizes.metadata_bytes>base->layout.options.metadata_budget_bytes-base->reserved_metadata ||
       sizes.device_bytes>UINT64_MAX-p->sizes.device_bytes || sizes.metadata_bytes>UINT64_MAX-p->sizes.metadata_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Original serial kept point exceeds the remaining family envelope");
    lie_cuda_qwen_serial_kept *s=calloc(1,sizeof(*s));if(!s)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original serial kept-State metadata");
    s->owner=p;s->next=p->kept;s->sizes=sizes;s->generation=p->generation;s->use_mtp=use_mtp;s->phase=LIE_QKEPT_PLANNED;
    s->value=(lie_qcol_snapshot){.refs=1,.slot=0,.position=p->compute.positions[0]+point,.mtp_length=(uint32_t)mtp,
        .row=point,.at=0,.interior=point<p->rows,.kept=(int32_t)point,.starts={0,(int32_t)point},.device_bytes=sizes.device_bytes};
    base->reserved_device+=sizes.device_bytes;base->reserved_metadata+=sizes.metadata_bytes;
    p->sizes.device_bytes+=sizes.device_bytes;p->sizes.metadata_bytes+=sizes.metadata_bytes;
    p->kept=s;++p->kept_count;p->active_kept=s;p->compute.checkpoints[0]=&s->value;*out=s;return LIE_OK;
}
static void history(lie_cuda_qwen_serial_kept *s) {
    lie_cuda_qwen_serial *p=s->owner;uint32_t n=p->resources->layout.state.state.history_rows;
    const int64_t *old=p->resources->state->states[0].history;
    for(uint32_t j=0;j<n;++j) {int64_t at=(int64_t)s->value.row-n+j;s->value.history[j]=at>=0?p->tokens[at]:old[n+at];}
}
static lie_status prepare(lie_cuda_qwen_serial_kept *s,lie_error *e) {
    lie_cuda_qwen_serial *p=s->owner;lie_qcol_snapshot *v=&s->value;lie_qcol_batch *b=p->compute.batch+1;
    uint64_t wide=(uint64_t)p->compute.c->hidden*p->compute.c->hc_streams*2;
    if(s->use_mtp)TRY(clone(p,lie_qcol_slice(b->b.tensors[LIE_QWB_STREAMS],(uint64_t)(v->row-1)*wide,wide),&v->tail,e));
    if(v->interior) {
        if(v->layers!=p->resources->layout.state.state.linear_layers ||
           (s->sizes.recurrent_bytes && !v->rec.data) || (s->sizes.convolution_bytes && !v->conv.data))
            return fail(e,LIE_BACKEND_FAILED,"Original serial interior recurrent snapshot is incomplete");
        TRY(clone(p,p->resources->state_view.states[0].ple_tail,&v->ple_tail,e));history(s);
        if(p->compute.c->ple_count && v->ple_tail.bytes) {
            uint32_t channels=(uint32_t)(wide/2);
            lie_cuda_window_shift_serial_args a={.abi_version=1,.struct_bytes=sizeof(a),.layers=1,
                .rows=v->row,.max_rows=v->row,.keep=v->row,.channels=channels,.taps=(p->compute.c->ple_kernel-1)*p->compute.c->ngram_size,
                .row_stride=channels,.layer_stride=(uint64_t)v->row*channels,.launch=p->compute.shift,.stream=p->compute.stream,
                .old=v->ple_tail,.new_rows=lie_qcol_slice(b->b.tensors[LIE_QWB_PLE_NROW],0,(uint64_t)v->row*wide)};
            TRY(lie_cuda_window_shift_serial_guard_enqueue(&a,guard(p),e));
        }
        v->prepared=1;
    }
    s->phase=LIE_QKEPT_PREPARED;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_kept_prepare(lie_cuda_qwen_serial_kept *s,lie_error *e) {
    TRY(current(s,e));lie_cuda_qwen_serial *p=s->owner;
    if(s->phase!=LIE_QKEPT_PLANNED || (p->phase!=LIE_QSER_OUTPUT && p->phase!=LIE_QSER_ACCEPTABLE) || !p->compute.serial_finished)
        return fail(e,LIE_INVALID,"Original serial snapshot preparation must follow main forward and precede MTP");
    lie_status r=prepare(s,e);return r==LIE_OK?r:lie_qser_poison(p,r);
}
static lie_status boundary(lie_cuda_qwen_serial_kept *s,lie_error *e) {
    lie_cuda_qwen_serial *p=s->owner;const lie_cuda_qwen_slot_view *st=p->resources->state_view.states;
    uint32_t n=p->resources->layout.state.state.linear_layers,bank=n?st->cur[0]:0;
    if(bank>1)return fail(e,LIE_BACKEND_FAILED,"Original serial snapshot recurrent bank is invalid");
    for(uint32_t i=0;i<n;++i)if(st->cur[i]!=bank)return fail(e,LIE_BACKEND_FAILED,"Original serial State.snapshot recurrent layers are out of step");
    TRY(clone(p,lie_qcol_slice(st->rec,(uint64_t)bank*s->sizes.recurrent_bytes,s->sizes.recurrent_bytes),&s->value.rec,e));
    TRY(clone(p,st->conv,&s->value.conv,e));TRY(clone(p,st->ple_tail,&s->value.ple_tail,e));
    uint32_t h=p->resources->layout.state.state.history_rows;
    if(h)memcpy(s->value.history,p->resources->state->states[0].history,(size_t)h*8);
    s->value.prepared=1;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_kept_finalize(lie_cuda_qwen_serial_kept *s,lie_error *e) {
    TRY(current(s,e));lie_cuda_qwen_serial *p=s->owner;
    if(s->phase!=LIE_QKEPT_PREPARED || p->phase!=LIE_QSER_COMMITTED || p->output_borrowed || !p->compute.serial_committed ||
       s->value.position>p->compute.positions[0] || s->value.mtp_length>p->compute.mtp_positions[0])
        return fail(e,LIE_INVALID,"Original serial snapshot finalization must follow complete MTP and main commit");
    if(!s->value.interior) {lie_status r=boundary(s,e);if(r!=LIE_OK)return lie_qser_poison(p,r);}
    if(!s->value.prepared)return lie_qser_poison(p,fail(e,LIE_BACKEND_FAILED,"Original serial kept State was not prepared"));
    p->compute.checkpoints[0]=NULL;p->active_kept=NULL;s->phase=LIE_QKEPT_READY;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_kept_get(lie_cuda_qwen_serial_kept *s,lie_cuda_qwen_serial_kept_view *out,lie_error *e) {
    TRY(checked(s,0,e));lie_cuda_qwen_serial *p=s->owner;
    if(s->phase!=LIE_QKEPT_READY || s->borrowed || !lie_qser_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_kept_view)))
        return fail(e,LIE_INVALID,"Original serial queued kept view is unfinished, borrowed or aliases retained storage");
    *out=(lie_cuda_qwen_serial_kept_view){.position=s->value.position,.mtp_length=s->value.mtp_length,
        .history_rows=p->resources->layout.state.state.history_rows,.recurrent=s->value.rec,.convolution=s->value.conv,
        .ple_tail=s->value.ple_tail,.tail=s->value.tail,.guard=guard(p),.history=s->value.history,.stream=p->compute.stream};
    s->borrowed=1;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_kept_retire_ordered(lie_cuda_qwen_serial_kept *s,lie_error *e) {
    TRY(checked(s,0,e));if(s->phase!=LIE_QKEPT_READY || !s->borrowed)return fail(e,LIE_INVALID,"Original serial kept view has no same-queue consumer loan");
    s->borrowed=0;return LIE_OK;
}
static lie_status eligible(lie_cuda_qwen_serial *p,lie_error *e) {
    TRY(lie_qser_owner(p,0,e));
    if((p->phase!=LIE_QSER_IDLE && p->phase!=LIE_QSER_COMMITTED) || p->active_kept || p->output_borrowed ||
       p->mtp_phase!=LIE_QSER_MTP_IDLE || p->warm_active || p->finish_queued)
        return fail(e,LIE_INVALID,"Original serial State restore retains numerical or output consumers");
    lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(p->compute.completion,&cs,e));
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original serial State restore requires retired external completion owners");
    return LIE_OK;
}
static lie_status restore(lie_cuda_qwen_serial *p,const lie_cuda_qwen_serial_kept *s,lie_error *e) {
    lie_cuda_qwen_slot_view *st=p->resources->state->views;
    TRY(copy(p,lie_qcol_slice(st->rec,0,s->sizes.recurrent_bytes),s->value.rec,s->sizes.recurrent_bytes,e));
    memset(p->resources->state->states[0].cur,0,sizeof(p->resources->state->states[0].cur));
    TRY(copy(p,st->conv,s->value.conv,s->sizes.convolution_bytes,e));TRY(copy(p,st->ple_tail,s->value.ple_tail,s->sizes.ple_tail_bytes,e));
    uint32_t n=p->resources->layout.state.state.history_rows;if(n)memcpy(p->resources->state->states[0].history,s->value.history,(size_t)n*8);
    TRY(lie_qcol_fill(st->pos,s->value.position,4,p->compute.stream,e));TRY(lie_qcol_fill(st->rope_delta,0,4,p->compute.stream,e));
    p->compute.mtp_drafted[0]=0;TRY(lie_qcol_fill(st->mtp_pos,s->value.mtp_length,4,p->compute.stream,e));
    p->compute.positions[0]=s->value.position;p->compute.mtp_positions[0]=s->value.mtp_length;
    for(unsigned i=0;i<2;++i) {
        p->compute.batch[i].rows=p->compute.batch[i].count=p->compute.batch[i].ends_count=p->compute.batch[i].pending_active=p->compute.batch[i].staged=0;
        p->compute.batch[i].pending=(lie_cuda_hc_writeback_args){0};
    }
    memset(p->resources->chain_rows,0,sizeof(p->resources->chain_rows));
    p->compute.serial_tokens=NULL;p->compute.serial_finished=p->compute.serial_committed=0;
    p->phase=LIE_QSER_IDLE;p->rows=p->diagnostic_queued=p->drained=0;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_kept_restore(lie_cuda_qwen_serial *p,lie_cuda_qwen_serial_kept *s,lie_error *e) {
    TRY(checked(s,0,e));TRY(eligible(p,e));
    if(p->cache && p->cache->count && !p->cache_enter)return fail(e,LIE_INVALID,"Original serial cache must invalidate branches before State restore");
    if(s->owner!=p || s->phase!=LIE_QKEPT_READY || s->borrowed || s->value.position>p->options.resources.capacity ||
       s->value.mtp_length>p->options.resources.capacity)return fail(e,LIE_INVALID,"Original serial restore needs its own retained ready snapshot");
    lie_status r=restore(p,s,e);return r==LIE_OK?r:lie_qser_poison(p,r);
}
static lie_status prefix(lie_cuda_qwen_serial *p,const lie_cuda_qwen_serial_kept *s,lie_error *e) {
    const lie_cuda_qwen_slot_view *to=p->resources->state_view.states,*from=s->owner->resources->state_view.states;
    lie_cuda_qwen_cache_prefix_args args={
        .abi_version=LIE_CUDA_QWEN_CACHE_PREFIX_ABI,.struct_bytes=sizeof(args),
        .position=s->value.position,.mtp_length=s->value.mtp_length,
        .index_ratio=p->compute.c->index_ratio,
        .source_position=s->owner->compute.positions[0],
        .source_mtp_length=s->owner->compute.mtp_positions[0],
        .destination_capacity=p->options.resources.capacity,
        .source_layout=&s->owner->resources->layout.state.state,
        .destination_layout=&p->resources->layout.state.state,
        .source=from,.destination=to,.stream=p->compute.stream};
    /* Transfer the retained asynchronous fault before any copied State can be
     * qualified by a later sampler. This is LIE lifetime/fault accounting,
     * separate from original State.copy_prefix numerical payload. */
    p->drained=0;TRY(lie_qcol_sticky(guard(p),guard(s->owner),1,p->compute.stream,e));
    TRY(lie_cuda_qwen_cache_prefix_enqueue(&args,e));
    return restore(p,s,e);
}
lie_status lie_cuda_qwen_serial_kept_copy_to(lie_cuda_qwen_serial *p,lie_cuda_qwen_serial_kept *s,lie_error *e) {
    TRY(checked(s,0,e));TRY(eligible(p,e));TRY(eligible(s->owner,e));lie_cuda_qwen_serial *source=s->owner;
    if(p->cache && p->cache->count && !p->cache_enter)return fail(e,LIE_INVALID,"Original serial cache must invalidate branches before prefix overwrite");
    if(p==source || s->phase!=LIE_QKEPT_READY || s->borrowed || p->compute.weights!=source->compute.weights ||
       p->compute.memory!=source->compute.memory || p->compute.stream!=source->compute.stream ||
       p->options.resources.kv_bits!=source->options.resources.kv_bits || s->value.position>p->options.resources.capacity ||
       s->value.mtp_length>p->options.resources.capacity || s->value.position>source->compute.positions[0] ||
       s->value.mtp_length>source->compute.mtp_positions[0] ||
       p->resources->layout.state.state.attention_layers!=source->resources->layout.state.state.attention_layers ||
       p->resources->layout.state.state.has_mtp!=source->resources->layout.state.state.has_mtp)
        return fail(e,LIE_INVALID,"Original serial cache-prefix copy needs distinct matching States and accepted extents");
    lie_status r=prefix(p,s,e);return r==LIE_OK?r:lie_qser_poison(p,r);
}
lie_status lie_cuda_qwen_serial_kept_snapshot(lie_cuda_qwen_serial_kept *s,lie_cuda_qwen_serial_kept_status *out,lie_error *e) {
    TRY(checked(s,1,e));lie_cuda_qwen_serial *p=s->owner;
    if(!lie_qser_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_kept_status)))return fail(e,LIE_INVALID,"Invalid original serial kept-State status destination");
    *out=(lie_cuda_qwen_serial_kept_status){.phase=s->phase,.position=s->value.position,.mtp_length=s->value.mtp_length,
        .point=s->value.row,.interior=s->value.interior,.layers=s->value.layers,.use_mtp=s->use_mtp,.borrowed=s->borrowed,
        .failed=p->phase==LIE_QSER_FAILED || s->closing,.closing=s->closing,.pins=s->pins,.window_generation=s->generation,
        .device_bytes=s->sizes.device_bytes,.metadata_bytes=s->sizes.metadata_bytes};return LIE_OK;
}
lie_status lie_qser_kept_close_admit(lie_cuda_qwen_serial_kept *s,uint32_t release_pins,lie_error *e) {
    TRY(checked(s,1,e));lie_cuda_qwen_serial *p=s->owner;
    if(s->pins!=release_pins ||
       ((s->borrowed || p->active_kept==s) && !(p->phase==LIE_QSER_FAILED && p->drained)))
        return fail(e,LIE_INVALID,"Original serial kept-State close retains bound numerical or view consumers");
    lie_cuda_qwen_serial *base_owner=family(p);
    for(lie_cuda_qwen_serial *q=base_owner;q;q=q==base_owner?base_owner->children:q->next)if(q->mtp_phase!=LIE_QSER_MTP_IDLE) {
        lie_cuda_span spans[]={s->value.rec,s->value.conv,s->value.ple_tail,s->value.tail};
        for(unsigned i=0;i<4;++i)if(overlap(spans[i].data,spans[i].bytes,q->mtp_window.streams.data,q->mtp_window.streams.bytes))
            return fail(e,LIE_INVALID,"Original serial kept-State close retains a live MTP source");
    }
    return LIE_OK;
}
lie_status lie_cuda_qwen_serial_kept_close(lie_cuda_qwen_serial_kept **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing original serial kept-State handle");
    lie_cuda_qwen_serial_kept *s=*out;
    if(!s)return LIE_OK;
    TRY(checked(s,1,e));lie_cuda_qwen_serial *p=s->owner;
    if(!lie_qser_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_kept *)))return fail(e,LIE_INVALID,"Original serial kept-State close destination aliases retained storage");
    TRY(lie_qser_kept_close_admit(s,0,e));
    s->closing=1;
    TRY(lie_qcol_retire(&p->compute,&s->value.rec,e));TRY(lie_qcol_retire(&p->compute,&s->value.conv,e));
    TRY(lie_qcol_retire(&p->compute,&s->value.ple_tail,e));TRY(lie_qcol_retire(&p->compute,&s->value.tail,e));
    lie_cuda_qwen_serial_kept **at=&p->kept;while(*at && *at!=s)at=&(*at)->next;
    if(!*at)return fail(e,LIE_BACKEND_FAILED,"Original serial kept-State parent link is missing");
    lie_cuda_qwen_serial_resources *base=family(p)->resources;
    base->reserved_device-=s->sizes.device_bytes;base->reserved_metadata-=s->sizes.metadata_bytes;
    p->sizes.device_bytes-=s->sizes.device_bytes;p->sizes.metadata_bytes-=s->sizes.metadata_bytes;
    if(p->active_kept==s) {p->active_kept=NULL;p->compute.checkpoints[0]=NULL;}
    *at=s->next;--p->kept_count;free(s);*out=NULL;return LIE_OK;
}
