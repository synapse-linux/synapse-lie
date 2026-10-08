/* SPDX-License-Identifier: MIT */
/* Original decode.prefill_begin/chunk/loop, before grammar and first sampling. */
#include "cuda_qwen_serial_internal.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static lie_status result(cudaError_t r,lie_error *e) {return r==cudaSuccess?LIE_OK:fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(r));}
static int overlap(const void *a,uint64_t n,const void *b,uint64_t m) {
    if(!a || !b || !n || !m)return 0;
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;
    return x<=y?y-x<n:x-y<m;
}
static lie_cuda_qwen_serial_resources *family(lie_cuda_qwen_serial *p) {return p->parent?p->parent->resources:p->resources;}
static lie_cuda_span guard(lie_cuda_qwen_serial *p) {return lie_qcol_slice(p->compute.batch[0].flags[0],0,4);}
static lie_status checked(lie_cuda_qwen_serial_prefill *f,uint32_t failed,lie_error *e) {
    if(!f || !f->owner)return fail(e,LIE_INVALID,"Missing original serial prefill owner");
    lie_cuda_qwen_serial *p=f->owner;TRY(lie_qser_owner(p,1,e));
    if(p->prefill!=f || p->prefill_enter)return fail(e,LIE_INVALID,"Original serial prefill is detached or reentered");
    p->prefill_enter=1;lie_status r=lie_qser_owner(p,failed,e);p->prefill_enter=0;if(r!=LIE_OK)return r;
    if(!failed && (f->phase==LIE_QPREF_FAILED || f->closing))return fail(e,LIE_BACKEND_FAILED,"Original serial prefill is poisoned or closing");
    return LIE_OK;
}
static lie_status poison(lie_cuda_qwen_serial_prefill *f,lie_status r) {
    f->phase=LIE_QPREF_FAILED;return lie_qser_poison(f->owner,r);
}
static int order(const void *a,const void *b) {uint32_t x=*(const uint32_t *)a,y=*(const uint32_t *)b;return x<y?-1:x>y;}
static int retained(lie_cuda_qwen_serial *p,lie_cuda_qwen_serial_kept *s) {
    for(lie_cuda_qwen_serial_kept *q=p->kept;q;q=q->next)if(q==s)return 1;
    return 0;
}
lie_status lie_cuda_qwen_serial_prefill_begin(lie_cuda_qwen_serial *p,const lie_cuda_qwen_serial_prefill_options *o,
    lie_cuda_qwen_serial_prefill **out,lie_error *e) {
    TRY(lie_qser_owner(p,0,e));
    if(p->cache && p->cache->count && !p->cache_enter)return fail(e,LIE_INVALID,"Original serial cache must select/invalidate before a fresh or resumed prefill");
    if(!lie_qser_destination(p,o,sizeof(*o),_Alignof(lie_cuda_qwen_serial_prefill_options)) ||
       !lie_qser_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_prefill *)) || *out ||
       overlap(o,sizeof(*o),out,sizeof(*out)) || o->abi_version!=1 || o->struct_bytes!=sizeof(*o) ||
       !o->rows || o->rows>p->options.resources.capacity || o->mtp>1 || o->has_keep_at>1 || o->emit_kept>1 ||
       !lie_qser_destination(p,o->tokens,(size_t)o->rows*4,_Alignof(int32_t)) ||
       (o->stop_count && (!lie_qser_destination(p,o->stops,(size_t)o->stop_count*8,_Alignof(int64_t)))) ||
       overlap(o->tokens,(uint64_t)o->rows*4,out,sizeof(*out)) || overlap(o->stops,(uint64_t)o->stop_count*8,out,sizeof(*out)) ||
       p->prefill || p->active_kept || p->output_borrowed || p->mtp_phase!=LIE_QSER_MTP_IDLE || p->warm_active || p->finish_queued ||
       (p->phase!=LIE_QSER_IDLE && p->phase!=LIE_QSER_COMMITTED))
        return fail(e,LIE_INVALID,"Original serial prefill retains consumers or has invalid prompt metadata");
    uint32_t start=0;
    if(o->resume) {
        lie_cuda_qwen_serial_kept *s=o->resume;
        if(!retained(p,s) || s->owner!=p || s->phase!=LIE_QKEPT_READY || s->borrowed || s->closing || s->pins==UINT32_MAX ||
           !s->value.position || s->value.position>=o->rows || s->value.mtp_length>p->options.resources.capacity)
            return fail(e,LIE_INVALID,"Original serial resumed prompt must extend its retained same-State prefix");
        start=s->value.position;
        if(o->has_keep_at && o->keep_at==start && s->pins>UINT32_MAX-2)
            return fail(e,LIE_RESOURCE_LIMIT,"Original serial resume/final-kept pin count is exhausted");
    }
    if(o->has_keep_at && (o->keep_at<start || o->keep_at>o->rows))return fail(e,LIE_INVALID,"Original serial keep point is outside the prefilled range");
    for(uint32_t i=0;i<o->rows;++i)if(o->tokens[i]<0 || (uint32_t)o->tokens[i]>=p->compute.c->vocab)
        return fail(e,LIE_INVALID,"Original serial prompt contains a token outside the vocabulary");
    lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(p->compute.completion,&cs,e));
    lie_cuda_qwen_serial_resources *base=family(p);
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE || (base->active && base->active!=p->resources))
        return fail(e,LIE_INVALID,"Original serial prefill requires retired completion and family scratch owners");
    lie_cuda_qwen_serial_prefill_sizes sizes;TRY(lie_cuda_qwen_serial_prefill_plan(p->compute.host,&p->options,p->parent!=NULL,o->rows,o->stop_count,&sizes,e));
    if(sizes.device_bytes>base->layout.options.device_budget_bytes-base->reserved_device ||
       sizes.metadata_bytes>base->layout.options.metadata_budget_bytes-base->reserved_metadata ||
       sizes.device_bytes>UINT64_MAX-p->sizes.device_bytes || sizes.metadata_bytes>UINT64_MAX-p->sizes.metadata_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Original serial prefill exceeds the remaining family envelope");
    lie_cuda_qwen_serial_prefill *f=calloc(1,sizeof(*f));if(!f)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original serial prefill owner");
    f->owner=p;f->options=*o;f->options.tokens=NULL;f->options.stops=NULL;f->options.resume=NULL;f->sizes=sizes;
    f->phase=LIE_QPREF_BEGIN;f->start=start;f->resume=o->resume;
    f->use_mtp=o->mtp && !p->parent && p->mtp_tokens && lie_cuda_qwen_weights_mtp(p->compute.weights);
    base->reserved_device+=sizes.device_bytes;base->reserved_metadata+=sizes.metadata_bytes;
    p->sizes.device_bytes+=sizes.device_bytes;p->sizes.metadata_bytes+=sizes.metadata_bytes;
    p->prefill=f;p->prefill_active=1;*out=f;
    if(f->resume) {++f->resume->pins;f->resume_pinned=1;}
    if(o->has_keep_at && o->keep_at==start && f->resume) {f->saved=f->resume;++f->saved->pins;f->saved_pinned=1;}
    f->tokens=malloc((size_t)o->rows*4);if(o->stop_count)f->stops=malloc((size_t)o->stop_count*4);
    if(!f->tokens || (o->stop_count && !f->stops))return poison(f,fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate immutable original serial prompt/stops"));
    memcpy(f->tokens,o->tokens,(size_t)o->rows*4);
    for(uint32_t i=0;i<o->stop_count;++i)if(o->stops[i]>(int64_t)start && o->stops[i]<(int64_t)o->rows)f->stops[f->stop_count++]=(uint32_t)o->stops[i];
    if(f->stop_count) {
        qsort(f->stops,f->stop_count,sizeof(*f->stops),order);uint32_t n=1;
        for(uint32_t i=1;i<f->stop_count;++i)if(f->stops[i]!=f->stops[n-1])f->stops[n++]=f->stops[i];
        f->stop_count=n;
    }
    return LIE_OK;
}
static lie_status clone(lie_cuda_qwen_serial_prefill *f,lie_cuda_span source,lie_cuda_span *out,lie_error *e) {
    lie_cuda_qwen_serial *p=f->owner;
    if(!source.data || !source.bytes || source.bytes>SIZE_MAX)return fail(e,LIE_BACKEND_FAILED,"Original serial prefill clone exceeds its source extent");
    TRY(lie_qcol_allocate(&p->compute,source.bytes,out,e));p->drained=0;
    return result(cudaMemcpyAsync(out->data,source.data,(size_t)source.bytes,cudaMemcpyDeviceToDevice,p->compute.stream),e);
}
static lie_status close_kept(lie_cuda_qwen_serial_kept **s,lie_error *e) {
    if(!*s)return LIE_OK;
    lie_cuda_qwen_serial_kept *q=*s;
    lie_status r=lie_cuda_qwen_serial_kept_close(&q,e);
    *s=q;
    return r;
}
static lie_status saved_drop(lie_cuda_qwen_serial_prefill *f,lie_error *e) {
    if(f->saved_pinned) {--f->saved->pins;f->saved_pinned=0;}
    if(f->saved_owned) {TRY(close_kept(&f->saved,e));f->saved_owned=0;}f->saved=NULL;return LIE_OK;
}
static void next_phase(lie_cuda_qwen_serial_prefill *f) {f->phase=f->start==f->options.rows?LIE_QPREF_READY:LIE_QPREF_CHUNK_BEGIN;}
static lie_status mtp_begin(lie_cuda_qwen_serial_prefill *f,uint32_t resume,lie_error *e) {
    lie_cuda_qwen_serial *p=f->owner;uint32_t rows=resume?1:f->end-f->start-(f->end==f->options.rows);
    lie_cuda_span source=resume?f->resume->value.tail:lie_qcol_slice(f->main_streams,0,(uint64_t)rows*f->sizes.last_streams_bytes);
    lie_cuda_qwen_serial_mtp_window w={.abi_version=1,.struct_bytes=sizeof(w),.prefill=1,.last_only=1,.logits=0,.rows=rows,
        .kind=LIE_QSER_MTP_PREFILL,.tokens=f->tokens+f->start+(resume?0:1),.streams=source};
    lie_cuda_qwen_serial_mtp_ticket ticket;uint32_t accepted=0;TRY(lie_cuda_qwen_serial_mtp_begin(p,&w,&ticket,&accepted,e));
    if(accepted) {f->mtp_ticket=ticket;f->phase=resume?LIE_QPREF_RESUME_MTP:LIE_QPREF_MTP;}return LIE_OK;
}
static lie_status mtp_step(lie_cuda_qwen_serial_prefill *f,uint32_t resume,lie_error *e) {
    lie_cuda_qwen_serial *p=f->owner;
    if(p->mtp_phase!=LIE_QSER_MTP_OUTPUT)return lie_cuda_qwen_serial_mtp_step(p,e);
    lie_cuda_qwen_serial_mtp_output out;TRY(lie_cuda_qwen_serial_mtp_output_get(p,f->mtp_ticket,&out,e));
    TRY(lie_cuda_qwen_serial_mtp_output_retire_ordered(p,f->mtp_ticket,e));
    f->main_streams=(lie_cuda_span){0};f->phase=resume?LIE_QPREF_CHUNK_BEGIN:LIE_QPREF_COMMIT;return LIE_OK;
}
static lie_status chunk_begin(lie_cuda_qwen_serial_prefill *f,lie_error *e) {
    lie_cuda_qwen_serial *p=f->owner;uint32_t limit=f->options.rows;lie_qser_prefill_piece piece;
    TRY(lie_qser_prefill_piece_plan(limit,p->options.resources.prefill_rows,f->start,f->options.has_keep_at,f->options.keep_at,f->stops,f->stop_count,&piece,e));
    uint32_t end=piece.end,point=piece.point,forecast=piece.next_rows;
    lie_cuda_qwen_serial_window w={.abi_version=1,.struct_bytes=sizeof(w),.prefill=1,.logits=end==limit,.rows=end-f->start,
        .next_rows=forecast,.tokens=f->tokens+f->start,.next_tokens=forecast?f->tokens+end:NULL};
    lie_cuda_qwen_serial_ticket ticket;uint32_t accepted=0;TRY(lie_cuda_qwen_serial_begin(p,&w,&ticket,&accepted,e));if(!accepted)return LIE_OK;
    f->main_ticket=ticket;f->end=end;f->point=point;f->phase=LIE_QPREF_MAIN;
    if(point) {lie_cuda_qwen_serial_kept *s=NULL;lie_status r=lie_cuda_qwen_serial_kept_begin(p,ticket,point-f->start,f->use_mtp,&s,e);f->cut=s;return r;}
    return LIE_OK;
}
static lie_status chunk_clone(lie_cuda_qwen_serial_prefill *f,lie_error *e) {
    lie_cuda_qwen_serial *p=f->owner;lie_cuda_qwen_serial_output out;TRY(lie_cuda_qwen_serial_output_get(p,f->main_ticket,&out,e));
    if(out.rows!=f->end-f->start || out.stream!=p->compute.stream || out.logit_rows!=(f->end==f->options.rows))
        return fail(e,LIE_BACKEND_FAILED,"Original serial prompt output shape or queue changed");
    /* Exactly original: final logits clone, last residual clone, kept-point
     * clones, shifted MTP, main commit, then boundary snapshot. */
    if(f->end==f->options.rows)TRY(clone(f,out.logits,&f->logits,e));
    TRY(clone(f,lie_qcol_slice(out.streams,(uint64_t)(out.rows-1)*f->sizes.last_streams_bytes,f->sizes.last_streams_bytes),&f->next_last,e));
    TRY(lie_qcol_retire(&p->compute,&f->last_streams,e));f->last_streams=f->next_last;f->next_last=(lie_cuda_span){0};
    if(f->cut)TRY(lie_cuda_qwen_serial_kept_prepare(f->cut,e));
    f->main_streams=out.streams;TRY(lie_cuda_qwen_serial_output_retire_cloned(p,f->main_ticket,e));
    f->phase=f->use_mtp && out.rows>(f->end==f->options.rows)?LIE_QPREF_MTP_BEGIN:LIE_QPREF_COMMIT;return LIE_OK;
}
static lie_status chunk_commit(lie_cuda_qwen_serial_prefill *f,lie_error *e) {
    lie_cuda_qwen_serial *p=f->owner;TRY(lie_cuda_qwen_serial_commit(p,f->main_ticket,f->end-f->start,e));
    if(f->cut) {
        TRY(lie_cuda_qwen_serial_kept_finalize(f->cut,e));f->pending=f->cut;f->cut=NULL;
        if(!f->options.has_keep_at || f->point==f->options.keep_at) {
            TRY(saved_drop(f,e));f->saved=f->pending;f->saved_owned=f->saved_pinned=1;++f->saved->pins;
        }
    }
    if(f->chunks==UINT64_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original serial prefill chunk counter is exhausted");
    ++f->chunks;f->start=f->end;f->main_streams=(lie_cuda_span){0};
    if(f->pending && f->options.emit_kept) {f->phase=LIE_QPREF_KEEP;return LIE_OK;}
    if(f->pending!=f->saved)TRY(close_kept(&f->pending,e));
    f->pending=NULL;
    next_phase(f);
    return LIE_OK;
}
static lie_status progress(lie_cuda_qwen_serial_prefill *f,lie_error *e) {
    lie_cuda_qwen_serial *p=f->owner;
    switch(f->phase) {
        case LIE_QPREF_BEGIN:
            if(f->resume) {
                TRY(lie_cuda_qwen_serial_kept_restore(p,f->resume,e));
                f->phase=f->use_mtp && f->resume->value.tail.bytes?LIE_QPREF_RESUME_MTP_BEGIN:LIE_QPREF_CHUNK_BEGIN;
            } else {TRY(lie_cuda_qwen_serial_reset(p,e));f->phase=LIE_QPREF_CHUNK_BEGIN;}return LIE_OK;
        case LIE_QPREF_RESUME_MTP_BEGIN:return mtp_begin(f,1,e);
        case LIE_QPREF_RESUME_MTP:return mtp_step(f,1,e);
        case LIE_QPREF_CHUNK_BEGIN:return chunk_begin(f,e);
        case LIE_QPREF_MAIN:
            if(p->phase==LIE_QSER_OUTPUT) {f->phase=LIE_QPREF_CLONE;return LIE_OK;}return lie_cuda_qwen_serial_step(p,e);
        case LIE_QPREF_CLONE:return chunk_clone(f,e);
        case LIE_QPREF_MTP_BEGIN:return mtp_begin(f,0,e);
        case LIE_QPREF_MTP:return mtp_step(f,0,e);
        case LIE_QPREF_COMMIT:return chunk_commit(f,e);
        default:return LIE_OK;
    }
}
lie_status lie_cuda_qwen_serial_prefill_step(lie_cuda_qwen_serial_prefill *f,lie_error *e) {
    TRY(checked(f,0,e));lie_cuda_qwen_serial *p=f->owner;p->prefill_enter=1;
    lie_status r=progress(f,e);p->prefill_enter=0;return r==LIE_OK?r:poison(f,r);
}
lie_status lie_cuda_qwen_serial_prefill_kept_take(lie_cuda_qwen_serial_prefill *f,lie_cuda_qwen_serial_kept **out,uint32_t *position,lie_error *e) {
    TRY(checked(f,0,e));lie_cuda_qwen_serial *p=f->owner;
    if(!lie_qser_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_kept *)) || *out ||
       !lie_qser_destination(p,position,sizeof(*position),_Alignof(uint32_t)) || overlap(out,sizeof(*out),position,sizeof(*position)) ||
       (f->phase!=LIE_QPREF_KEEP && !(f->phase==LIE_QPREF_READY && f->saved_owned)))
        return fail(e,LIE_INVALID,"Original serial prefill has no transferable kept callback/final State");
    lie_cuda_qwen_serial_kept *s=f->phase==LIE_QPREF_KEEP?f->pending:f->saved;
    if(!s)return fail(e,LIE_BACKEND_FAILED,"Original serial kept callback lost its State");
    *out=s;*position=s->value.position;
    if(s==f->saved)f->saved_owned=0;
    if(f->phase==LIE_QPREF_KEEP) {f->pending=NULL;next_phase(f);}return LIE_OK;
}
lie_status lie_cuda_qwen_serial_prefill_output_get(lie_cuda_qwen_serial_prefill *f,lie_cuda_qwen_serial_prefill_output *out,lie_error *e) {
    TRY(checked(f,0,e));lie_cuda_qwen_serial *p=f->owner;
    if(f->phase!=LIE_QPREF_READY || f->borrowed || !lie_qser_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_prefill_output)))
        return fail(e,LIE_INVALID,"Original serial prefill clones are unfinished, borrowed or aliased");
    lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(p->compute.completion,&cs,e));
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original first sampler requires the idle shared completion");
    if(f->logits.bytes!=f->sizes.logits_bytes || f->last_streams.bytes!=f->sizes.last_streams_bytes)
        return poison(f,fail(e,LIE_BACKEND_FAILED,"Original serial final logits/residual clone is incomplete"));
    lie_status r=result(cudaMemcpyAsync(p->compute.pinned.data,guard(p).data,4,cudaMemcpyDeviceToHost,p->compute.stream),e);
    if(r!=LIE_OK)return poison(f,r);
    f->frontier_generation=cs.generation;f->frontier_completed=cs.completed;f->borrowed=1;f->phase=LIE_QPREF_BORROWED;
    *out=(lie_cuda_qwen_serial_prefill_output){.position=f->options.rows,.vocabulary=p->compute.c->vocab,
        .logits=f->logits,.last_streams=f->last_streams,.guard=guard(p),.stream=p->compute.stream,.kept=f->saved};return LIE_OK;
}
lie_status lie_cuda_qwen_serial_prefill_output_retire(lie_cuda_qwen_serial_prefill *f,lie_cuda_completion_ticket point,uint32_t *ready,lie_error *e) {
    TRY(checked(f,0,e));lie_cuda_qwen_serial *p=f->owner;
    if(f->phase!=LIE_QPREF_BORROWED || !f->borrowed || !lie_qser_destination(p,ready,sizeof(*ready),_Alignof(uint32_t)))
        return fail(e,LIE_INVALID,"Original serial prefill has no retained first-token consumer");
    uint32_t done=0;lie_status r=lie_qser_completed(p,point,f->frontier_generation,f->frontier_completed,&done,e);
    if(r!=LIE_OK)return r==LIE_INVALID?r:poison(f,r);
    *ready=done;
    if(!done)return LIE_OK;
    uint32_t status;memcpy(&status,p->compute.pinned.data,4);
    if(status) {*ready=0;return poison(f,fail(e,LIE_BACKEND_FAILED,"Original serial prefill guard rejected queued work"));}
    f->borrowed=0;f->phase=LIE_QPREF_DONE;p->prefill_active=0;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_prefill_snapshot(lie_cuda_qwen_serial_prefill *f,lie_cuda_qwen_serial_prefill_status *out,lie_error *e) {
    TRY(checked(f,1,e));lie_cuda_qwen_serial *p=f->owner;
    if(!lie_qser_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_prefill_status)))return fail(e,LIE_INVALID,"Invalid original serial prefill status destination");
    *out=(lie_cuda_qwen_serial_prefill_status){.phase=p->phase==LIE_QSER_FAILED?LIE_QPREF_FAILED:f->phase,
        .start=f->start,.end=f->end,.rows=f->options.rows,.point=f->point,.use_mtp=f->use_mtp,.stops=f->stop_count,
        .output_borrowed=f->borrowed,.poll_required=p->phase==LIE_QSER_STAGE || p->mtp_phase==LIE_QSER_MTP_STAGE,.closing=f->closing,
        .chunks=f->chunks,.device_bytes=f->sizes.device_bytes,.metadata_bytes=f->sizes.metadata_bytes};return LIE_OK;
}
lie_status lie_cuda_qwen_serial_prefill_abort(lie_cuda_qwen_serial_prefill *f,lie_error *e) {
    TRY(checked(f,1,e));lie_cuda_qwen_serial *p=f->owner;
    TRY(lie_cuda_qwen_serial_abort(p,e));f->phase=LIE_QPREF_FAILED;f->borrowed=0;p->prefill_active=0;return LIE_OK;
}
static int live_source(lie_cuda_qwen_serial_prefill *f) {
    lie_cuda_qwen_serial *p=f->owner,*base=p->parent?p->parent:p;
    lie_cuda_span held[]={f->logits,f->last_streams,f->next_last};
    lie_cuda_qwen_serial_kept *kept[]={f->cut,f->pending,f->saved_owned?f->saved:NULL};
    for(lie_cuda_qwen_serial *q=base;q;q=q==base?base->children:q->next)if(q->mtp_phase!=LIE_QSER_MTP_IDLE) {
        for(unsigned i=0;i<3;++i)if(overlap(held[i].data,held[i].bytes,q->mtp_window.streams.data,q->mtp_window.streams.bytes))return 1;
        for(unsigned i=0;i<3;++i)if(kept[i]) {
            lie_cuda_span spans[]={kept[i]->value.rec,kept[i]->value.conv,kept[i]->value.ple_tail,kept[i]->value.tail};
            for(unsigned j=0;j<4;++j)if(overlap(spans[j].data,spans[j].bytes,q->mtp_window.streams.data,q->mtp_window.streams.bytes))return 1;
        }
    }
    return 0;
}
static int retained_kept_consumer(lie_cuda_qwen_serial_prefill *f) {
    lie_cuda_qwen_serial_kept *kept[]={f->cut,f->pending,f->saved_owned?f->saved:NULL};
    uint32_t drained=f->owner->phase==LIE_QSER_FAILED && f->owner->drained;
    for(unsigned i=0;i<3;++i)if(kept[i]) {
        uint32_t own_pins=kept[i]==f->saved?f->saved_pinned:0;
        if(kept[i]->pins>own_pins || (kept[i]->borrowed && !drained))return 1;
    }
    return 0;
}
lie_status lie_cuda_qwen_serial_prefill_close(lie_cuda_qwen_serial_prefill **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing original serial prefill handle");
    lie_cuda_qwen_serial_prefill *f=*out;
    if(!f)return LIE_OK;
    TRY(checked(f,1,e));lie_cuda_qwen_serial *p=f->owner;
    if(!lie_qser_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_prefill *)) || f->draft_pins || live_source(f) || retained_kept_consumer(f) ||
       (f->phase!=LIE_QPREF_DONE && !(p->phase==LIE_QSER_FAILED && p->drained)))
        return fail(e,LIE_INVALID,"Original serial prefill close retains numerical/view/MTP consumers");
    f->closing=1;
    TRY(lie_qcol_retire(&p->compute,&f->logits,e));TRY(lie_qcol_retire(&p->compute,&f->last_streams,e));TRY(lie_qcol_retire(&p->compute,&f->next_last,e));
    if(f->resume_pinned) {--f->resume->pins;f->resume_pinned=0;}
    if(f->pending==f->saved)f->pending=NULL;
    TRY(close_kept(&f->cut,e));TRY(close_kept(&f->pending,e));TRY(saved_drop(f,e));
    lie_cuda_qwen_serial_resources *base=family(p);
    base->reserved_device-=f->sizes.device_bytes;base->reserved_metadata-=f->sizes.metadata_bytes;
    p->sizes.device_bytes-=f->sizes.device_bytes;p->sizes.metadata_bytes-=f->sizes.metadata_bytes;
    p->prefill=NULL;p->prefill_active=0;free(f->tokens);free(f->stops);free(f);*out=NULL;return LIE_OK;
}
