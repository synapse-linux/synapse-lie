/* SPDX-License-Identifier: MIT */
/* Original optional Graphs.warm then decode.warm synthetic prefill/reset. */
#include "cuda_qwen_serial_internal.h"
#include <stdio.h>
#include <stdlib.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static lie_status checked(lie_cuda_qwen_serial_prompt_warm *w,uint32_t failed,lie_error *e) {
    if(!w || !w->owner)return fail(e,LIE_INVALID,"Missing original prompt warm owner");
    lie_cuda_qwen_serial *p=w->owner;
    TRY(lie_qser_owner(p,1,e));
    if(p->prompt_warm!=w || p->prompt_warm_enter || p->sample_enter || p->prefill_enter)
        return fail(e,LIE_INVALID,"Original prompt warm is detached or reentered");
    p->prompt_warm_enter=1;p->sample_enter=p->sample_active && p->sample==w->sample;
    p->prefill_enter=p->prefill_active && p->prefill==w->prefill;
    lie_status r=lie_qser_owner(p,failed,e);p->prompt_warm_enter=p->sample_enter=p->prefill_enter=0;if(r!=LIE_OK)return r;
    if(!failed && (w->phase==LIE_QPW_FAILED || w->closing))return fail(e,LIE_BACKEND_FAILED,"Original prompt warm is poisoned or closing");
    return LIE_OK;
}
static lie_status poison(lie_cuda_qwen_serial_prompt_warm *w,lie_status r) {w->phase=LIE_QPW_FAILED;return lie_qser_poison(w->owner,r);}
lie_status lie_cuda_qwen_serial_prompt_warm_create(lie_cuda_qwen_serial *p,lie_cuda_qwen_serial_prompt_warm **out,lie_error *e) {
    TRY(lie_qser_owner(p,0,e));
    if(p->parent || p->children_count || p->prompt_warm || p->sample || p->prefill || p->cache || p->draft || p->decode || p->kept_count ||
       p->warm_active || p->active_kept || p->output_borrowed || p->finish_queued || p->mtp_phase!=LIE_QSER_MTP_IDLE ||
       (p->phase!=LIE_QSER_IDLE && p->phase!=LIE_QSER_COMMITTED) ||
       !lie_qser_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_prompt_warm *)) || *out ||
       (p->resources->active && p->resources->active!=p->resources))
        return fail(e,LIE_INVALID,"Original prompt warm requires an idle primary before request consumers/twins");
    lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(p->compute.completion,&cs,e));
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original prompt warm requires retired completion");
    uint64_t rows=(uint64_t)p->options.resources.prefill_rows+18+1;
    if(rows>p->options.resources.capacity)rows=p->options.resources.capacity;
    lie_qss_reservation held={0,0,sizeof(lie_cuda_qwen_serial_prompt_warm)+rows*4};
    if(held.metadata>SIZE_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original synthetic prompt exceeds HOST addressability");
    TRY(lie_qser_reserve(p,held,e));
    lie_cuda_qwen_serial_prompt_warm *w=calloc(1,(size_t)held.metadata);
    if(!w) {lie_qser_unreserve(p,&held);return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original synthetic prompt metadata");}
    w->owner=p;w->own=held;w->rows=(uint32_t)rows;w->keep_at=rows>1?(uint32_t)rows-1:1;w->tokens=(int32_t *)(w+1);
    w->use_mtp=!!(p->mtp_tokens && lie_cuda_qwen_weights_mtp(p->compute.weights));
    w->phase=LIE_QPW_GRAPH_BEGIN;p->prompt_warm=w;p->prompt_warm_active=1;*out=w;return LIE_OK;
}
static lie_status progress(lie_cuda_qwen_serial_prompt_warm *w,lie_error *e) {
    lie_cuda_qwen_serial *p=w->owner;
    if(w->phase==LIE_QPW_GRAPH_BEGIN) {
        if(!p->graphs || p->warm_phase==LIE_QSWARM_DONE) {w->graph_captures=p->warm_captures;w->phase=LIE_QPW_SAMPLE_BEGIN;return LIE_OK;}
        TRY(lie_cuda_qwen_serial_graph_warm_begin(p,p->options.resources.depth+1,e));w->phase=LIE_QPW_GRAPH;return LIE_OK;
    }
    if(w->phase==LIE_QPW_GRAPH) {
        if(p->warm_phase!=LIE_QSWARM_DONE)return lie_cuda_qwen_serial_graph_warm_step(p,e);
        w->graph_captures=p->warm_captures;w->phase=LIE_QPW_SAMPLE_BEGIN;return LIE_OK;
    }
    if(w->phase==LIE_QPW_SAMPLE_BEGIN) {
        /* Original warm sampling is absent/greedy, with NO reply constraint or
         * probability collector and no draft/decode. Exact private constructor
         * cost is C startup policy and still requires matched measurement. */
        lie_cuda_qwen_serial_sample_options o={.abi_version=1,.struct_bytes=sizeof(o)};
        lie_cuda_qwen_serial_sample *s=NULL;lie_status r=lie_cuda_qwen_serial_sample_create(p,&o,&s,e);w->sample=s;
        if(r!=LIE_OK)return r;
        w->phase=LIE_QPW_PREFILL_BEGIN;
        return LIE_OK;
    }
    if(w->phase==LIE_QPW_PREFILL_BEGIN) {
        lie_cuda_qwen_serial_prefill_options o={.abi_version=1,.struct_bytes=sizeof(o),.rows=w->rows,.mtp=1,
            .has_keep_at=1,.keep_at=w->keep_at,.tokens=w->tokens};
        lie_cuda_qwen_serial_prefill *f=NULL;lie_status r=lie_cuda_qwen_serial_prefill_begin(p,&o,&f,e);w->prefill=f;
        if(r!=LIE_OK)return r;
        w->phase=LIE_QPW_PREFILL;
        return LIE_OK;
    }
    if(w->phase==LIE_QPW_PREFILL) {
        if(w->prefill->phase!=LIE_QPREF_READY)return lie_cuda_qwen_serial_prefill_step(w->prefill,e);
        w->prefill_chunks=w->prefill->chunks;w->phase=LIE_QPW_FIRST_BEGIN;return LIE_OK;
    }
    if(w->phase==LIE_QPW_FIRST_BEGIN) {
        TRY(lie_cuda_qwen_serial_sample_first(w->sample,NULL,w->prefill,e));w->phase=LIE_QPW_FIRST;return LIE_OK;
    }
    if(w->phase==LIE_QPW_FIRST) {
        if(w->sample->phase!=LIE_QSS_DONE)return lie_cuda_qwen_serial_sample_step(w->sample,e);
        if(!w->sample->first || w->sample->kept!=1 || w->prefill->phase!=LIE_QPREF_DONE)
            return fail(e,LIE_BACKEND_FAILED,"Original synthetic first sample did not retire its exact prefill");
        w->first=w->sample->picks[0];TRY(lie_cuda_qwen_serial_sample_release(w->sample,e));w->phase=LIE_QPW_DROP_PREFILL;return LIE_OK;
    }
    if(w->phase==LIE_QPW_DROP_PREFILL) {
        lie_cuda_qwen_serial_prefill *f=w->prefill;lie_status r=lie_cuda_qwen_serial_prefill_close(&f,e);w->prefill=f;
        if(r!=LIE_OK)return r;
        w->phase=LIE_QPW_DROP_SAMPLE;
        return LIE_OK;
    }
    if(w->phase==LIE_QPW_DROP_SAMPLE) {
        lie_cuda_qwen_serial_sample *s=w->sample;lie_status r=lie_cuda_qwen_serial_sample_close(&s,e);w->sample=s;
        if(r!=LIE_OK)return r;
        w->phase=LIE_QPW_RESET;
        return LIE_OK;
    }
    if(w->phase==LIE_QPW_RESET) {
        if(!w->reset_queued) {TRY(lie_cuda_qwen_serial_reset(p,e));w->reset_queued=1;}
        /* Original warm ends after queuing reset, without another HOST fence.
         * Drop only scratch eligibility; all State/queue allocations survive. */
        TRY(lie_qser_prompt_warm_reset_ordered(p,e));w->phase=LIE_QPW_DONE;p->prompt_warm_active=0;return LIE_OK;
    }
    return LIE_OK;
}
lie_status lie_cuda_qwen_serial_prompt_warm_step(lie_cuda_qwen_serial_prompt_warm *w,lie_error *e) {
    TRY(checked(w,0,e));w->owner->prompt_warm_enter=1;lie_status r=progress(w,e);w->owner->prompt_warm_enter=0;return r==LIE_OK?r:poison(w,r);
}
lie_status lie_cuda_qwen_serial_prompt_warm_snapshot(lie_cuda_qwen_serial_prompt_warm *w,lie_cuda_qwen_serial_prompt_warm_status *out,lie_error *e) {
    TRY(checked(w,1,e));lie_cuda_qwen_serial *p=w->owner;
    if(!lie_qser_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_prompt_warm_status)))return fail(e,LIE_INVALID,"Invalid original prompt warm status destination");
    lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(p->compute.completion,&cs,e));
    *out=(lie_cuda_qwen_serial_prompt_warm_status){.phase=p->phase==LIE_QSER_FAILED?LIE_QPW_FAILED:w->phase,.rows=w->rows,
        .keep_at=w->keep_at,.use_mtp=w->use_mtp,.poll_required=p->phase==LIE_QSER_STAGE || p->mtp_phase==LIE_QSER_MTP_STAGE,
        .io_pending=p->compute.batch[0].io_active+p->compute.batch[1].io_active,.completion_pending=cs.phase==LIE_CUDA_COMPLETION_ARMED,
        .reset_queued=w->reset_queued,.closing=w->closing,.first=w->first,.graph_captures=w->graph_captures,
        .prefill_chunks=w->prefill_chunks,.metadata_bytes=w->own.metadata};return LIE_OK;
}
int lie_cuda_qwen_serial_prompt_warm_fd(const lie_cuda_qwen_serial_prompt_warm *w,uint32_t io,uint32_t kind) {
    return w?lie_cuda_qwen_serial_fd(w->owner,io,kind):-1;
}
static lie_status abort_owned(lie_cuda_qwen_serial_prompt_warm *w,lie_error *e) {
    lie_cuda_qwen_serial *p=w->owner;
    if(p->cache || p->draft || p->decode || p->sample!=w->sample || p->prefill!=w->prefill ||
       (p->resources->active && p->resources->active!=p->resources))
        return fail(e,LIE_INVALID,"Original prompt warm teardown refuses foreign consumers or scratch");
    if(w->sample)TRY(lie_cuda_qwen_serial_sample_abort(w->sample,e));
    if(w->prefill)TRY(lie_cuda_qwen_serial_prefill_abort(w->prefill,e));
    TRY(lie_cuda_qwen_serial_abort(p,e));w->aborted=1;w->phase=LIE_QPW_FAILED;p->prompt_warm_active=0;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_prompt_warm_abort(lie_cuda_qwen_serial_prompt_warm *w,lie_error *e) {
    TRY(checked(w,1,e));w->owner->prompt_warm_enter=1;lie_status r=abort_owned(w,e);w->owner->prompt_warm_enter=0;return r;
}
lie_status lie_cuda_qwen_serial_prompt_warm_close(lie_cuda_qwen_serial_prompt_warm **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing original prompt warm handle");
    lie_cuda_qwen_serial_prompt_warm *w=*out;
    if(!w)return LIE_OK;
    TRY(checked(w,1,e));lie_cuda_qwen_serial *p=w->owner;
    if(!lie_qser_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_prompt_warm *)) ||
       (w->phase!=LIE_QPW_DONE && w->phase!=LIE_QPW_FAILED))return fail(e,LIE_INVALID,"Original prompt warm close retains startup work");
    if((w->phase==LIE_QPW_FAILED || p->phase==LIE_QSER_FAILED) && !w->aborted)TRY(lie_cuda_qwen_serial_prompt_warm_abort(w,e));
    /* Retained partial concrete handles close under this owner; every failed
     * operation keeps the caller's original handle and its reservation. */
    p->prompt_warm_enter=1;
    lie_cuda_qwen_serial_sample *s=w->sample;lie_status r=lie_cuda_qwen_serial_sample_close(&s,e);w->sample=s;
    if(r==LIE_OK) {lie_cuda_qwen_serial_prefill *f=w->prefill;r=lie_cuda_qwen_serial_prefill_close(&f,e);w->prefill=f;}
    p->prompt_warm_enter=0;if(r!=LIE_OK)return r;
    w->closing=1;lie_qser_unreserve(p,&w->own);p->prompt_warm=NULL;p->prompt_warm_active=0;free(w);*out=NULL;return LIE_OK;
}
