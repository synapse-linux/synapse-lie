/* SPDX-License-Identifier: MIT */
/* Original FlashNextEngine.generate/_decode/_serial in the shared C17 core. */
#define _POSIX_C_SOURCE 200809L
#include "cuda_qwen_serial_internal.h"
#include <cuda_runtime_api.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static int overlap(const void *a,uint64_t n,const void *b,uint64_t m) {if(!a || !b || !n || !m)return 0;uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return x<=y?y-x<n:x-y<m;}
static lie_status now(uint64_t *out,lie_error *e) {
    struct timespec t;
    if(clock_gettime(CLOCK_MONOTONIC,&t)!=0 || t.tv_sec<0 || (uint64_t)t.tv_sec>(UINT64_MAX-(uint64_t)t.tv_nsec)/UINT64_C(1000000000))
        return fail(e,LIE_BACKEND_FAILED,"Cannot read original request prefill clock");
    *out=(uint64_t)t.tv_sec*UINT64_C(1000000000)+(uint64_t)t.tv_nsec;return LIE_OK;
}
static lie_cuda_qwen_serial *state(lie_cuda_qwen_serial_request *r) {
    return !r->input.drafts && r->fallback && r->fallback->twin?r->fallback->twin:r->owner;
}
static lie_status checked(lie_cuda_qwen_serial_request *r,uint32_t failed,lie_error *e) {
    if(!r || !r->owner)return fail(e,LIE_INVALID,"Missing original serial request owner");
    TRY(lie_qser_owner(r->owner,1,e));
    if(r->owner->request!=r || r->enter || r->callback_active)return fail(e,LIE_INVALID,"Original serial request is detached or reentered");
    if(!failed) {
        lie_cuda_qwen_serial *p=state(r);lie_cuda_qwen_serial_fallback *f=!r->input.drafts?r->fallback:NULL;
        r->enter=1;if(f)f->enter=1;
        p->sample_enter=p->sample_active && p->sample==(f?f->sample:r->sample);
        p->prefill_enter=p->prefill_active && p->prefill==(f?f->prefill:(r->cache?r->cache->prefill:NULL));
        p->cache_enter=p->cache_active && p->cache==r->cache;
        p->draft_enter=p->draft_active && p->draft==r->draft;
        p->decode_enter=p->decode_active && p->decode==(f?f->decode:r->decode);
        lie_status s=lie_qser_owner(p,0,e);
        r->enter=0;if(f)f->enter=0;p->sample_enter=p->prefill_enter=p->cache_enter=p->draft_enter=p->decode_enter=0;
        if(s!=LIE_OK)return s;
        if(r->phase==LIE_QREQ_FAILED || r->closing)return fail(e,LIE_BACKEND_FAILED,"Original serial request is poisoned or closing");
    }
    return LIE_OK;
}
static lie_status poison(lie_cuda_qwen_serial_request *r,lie_status s) {r->phase=LIE_QREQ_FAILED;return lie_qser_poison(r->owner,s);}
static lie_status foreign(lie_cuda_qwen_serial_request *r,lie_error *e) {
    lie_cuda_qwen_serial *p=r->owner;
    if(p->cache!=r->cache || p->sample!=r->sample || p->draft!=r->draft || p->decode!=r->decode || p->fallback!=r->fallback ||
       p->prefill!=(r->cache?r->cache->prefill:NULL) || p->prompt_warm || p->warm_active ||
       (p->resources->active && p->resources->active!=p->resources && (!r->fallback || !r->fallback->twin || p->resources->active!=r->fallback->twin->resources)))
        return fail(e,LIE_INVALID,"Original request teardown refuses foreign concrete consumers or scratch");
    return LIE_OK;
}
lie_status lie_cuda_qwen_serial_request_create(lie_cuda_qwen_serial *p,const lie_cuda_qwen_serial_request_options *o,
    const lie_cuda_qwen_serial_cache_markers *m,lie_cuda_qwen_serial_request **out,lie_error *e) {
    TRY(lie_qser_owner(p,0,e));
    if(p->parent || p->children_count || p->request || p->prompt_warm || p->fallback || p->sample || p->prefill || p->cache || p->draft || p->decode ||
       p->kept_count || p->warm_active || p->mtp_phase!=LIE_QSER_MTP_IDLE || p->output_borrowed || p->finish_queued || p->phase!=LIE_QSER_IDLE ||
       !lie_qser_destination(p,o,sizeof(*o),_Alignof(lie_cuda_qwen_serial_request_options)) || o->abi_version!=1 || o->struct_bytes!=sizeof(*o) ||
       !o->maximum_tokens || o->maximum_tokens>p->options.resources.capacity || o->maximum_tokens>UINT32_MAX-16 ||
       o->maximum_points>p->options.resources.capacity || !isfinite(o->confidence) || o->confidence<0 || o->confidence>1 ||
       !lie_qser_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_request *)) || *out || overlap(o,sizeof(*o),out,sizeof(*out)))
        return fail(e,LIE_INVALID,"Invalid original request construction or retained startup/consumers");
    if(m && (!lie_qser_destination(p,m,sizeof(*m),_Alignof(lie_cuda_qwen_serial_cache_markers)) || overlap(m,sizeof(*m),out,sizeof(*out)) ||
       (m->opener_count && (!lie_qser_destination(p,m->openers,(size_t)m->opener_count*4,_Alignof(int32_t)) || overlap(m->openers,(uint64_t)m->opener_count*4,out,sizeof(*out)))) ||
       (m->assistant_count && (!lie_qser_destination(p,m->assistant,(size_t)m->assistant_count*4,_Alignof(int32_t)) || overlap(m->assistant,(uint64_t)m->assistant_count*4,out,sizeof(*out))))))
        return fail(e,LIE_INVALID,"Original request marker metadata aliases retained storage");
    lie_qss_reservation held={0,0,sizeof(lie_cuda_qwen_serial_request)+(uint64_t)o->maximum_points*8+(uint64_t)p->options.resources.capacity*4};
    if(held.metadata>SIZE_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original request metadata exceeds HOST addressability");
    TRY(lie_qser_reserve(p,held,e));lie_cuda_qwen_serial_request *r=calloc(1,(size_t)held.metadata);
    if(!r) {lie_qser_unreserve(p,&held);return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original request metadata");}
    r->owner=p;r->options=*o;r->own=held;r->points=(int64_t *)(r+1);r->tokens=(int32_t *)(r->points+o->maximum_points);
    p->request=r;*out=r;r->phase=LIE_QREQ_FAILED;
    lie_cuda_qwen_serial_cache *c=NULL;lie_status s=lie_cuda_qwen_serial_cache_create(p,m,&c,e);r->cache=c;
    if(s!=LIE_OK)return poison(r,s);
    r->phase=LIE_QREQ_IDLE;
    return LIE_OK;
}
lie_status lie_cuda_qwen_serial_request_begin(lie_cuda_qwen_serial_request *r,const lie_cuda_qwen_serial_request_input *w,lie_error *e) {
    TRY(checked(r,0,e));lie_cuda_qwen_serial *p=r->owner;
    if(r->phase!=LIE_QREQ_IDLE || r->borrowed || r->sample || r->draft || r->decode ||
       !lie_qser_destination(p,w,sizeof(*w),_Alignof(lie_cuda_qwen_serial_request_input)) || w->abi_version!=1 || w->struct_bytes!=sizeof(*w) ||
       !w->rows || w->rows>p->options.resources.capacity || w->stop_eos>1 || w->drafts>1 || w->points_provided>1 ||
       (!w->points_provided && w->point_count) || w->point_count>r->options.maximum_points ||
       !lie_qser_destination(p,w->tokens,(size_t)w->rows*4,_Alignof(int32_t)) ||
       (w->point_count && !lie_qser_destination(p,w->points,(size_t)w->point_count*8,_Alignof(int64_t))) ||
       w->sample.abi_version!=1 || w->sample.struct_bytes!=sizeof(w->sample) || (w->sample.grammar && w->sample.probabilities) ||
       (!!w->sample.probabilities!=!!w->sample.logprob_lse))return fail(e,LIE_INVALID,"Invalid original physical request or retained result/reply");
    uint64_t used=(uint64_t)w->rows+p->options.resources.depth+1;
    if(used>=p->options.resources.capacity)return fail(e,LIE_RESOURCE_LIMIT,"Original prompt leaves no reply room after speculative reserve");
    uint64_t room=p->options.resources.capacity-used,count=w->maximum_tokens<1?1:(uint64_t)w->maximum_tokens;
    if(count>room)count=room;
    if(count>r->options.maximum_tokens)return fail(e,LIE_RESOURCE_LIMIT,"Original limited reply exceeds admitted output metadata");
    for(uint32_t i=0;i<w->rows;++i)if(w->tokens[i]<0 || (uint32_t)w->tokens[i]>=p->compute.c->vocab)
        return fail(e,LIE_INVALID,"Original request contains an invalid physical token");
    if(p->resources->active)return fail(e,LIE_INVALID,"Original request retains another State's scratch eligibility");
    lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(p->compute.completion,&cs,e));
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original request retains a foreign completion");
    if(w->drafts && p->options.resources.depth && (!p->mtp_tokens || !lie_cuda_qwen_weights_mtp(p->compute.weights)))
        return fail(e,LIE_INVALID,"Original speculative request requires the resident MTP model");
    if(w->sample.grammar) {
        lie_grammar_constraint_status g;TRY(lie_grammar_constraint_snapshot(w->sample.grammar,&g,e));
        if(g.failed || g.vocabulary!=p->compute.c->vocab || g.maximum_rows<p->options.resources.depth+1 || g.windows || g.advanced_tokens || g.holds)
            return fail(e,LIE_INVALID,"Original request requires a fresh exclusive reply grammar");
    }
    if(w->sample.probabilities) {uint32_t v;TRY(lie_probabilities_vocabulary(w->sample.probabilities,&v,e));
        if(v!=p->compute.c->vocab)return fail(e,LIE_INVALID,"Original reply probabilities differ from model vocabulary");}
    if(w->sample.grammar) {TRY(lie_grammar_constraint_hold(w->sample.grammar,e));r->pending_grammar=1;}
    if(w->sample.probabilities) {TRY(lie_probabilities_hold(w->sample.probabilities,e));r->pending_probabilities=1;}
    r->input=*w;r->input.tokens=NULL;r->input.points=NULL;memcpy(r->tokens,w->tokens,(size_t)w->rows*4);
    if(w->point_count)memcpy(r->points,w->points,(size_t)w->point_count*8);
    r->rows=w->rows;r->count=(uint32_t)count;r->cached=0;r->first=0;r->start_ns=r->end_ns=0;r->result=(lie_cuda_qwen_serial_request_result){0};
    r->decode_borrowed=r->fallback_borrowed=r->aborted=0;r->phase=w->drafts?LIE_QREQ_SAMPLE:(r->fallback?LIE_QREQ_FALLBACK_BEGIN:LIE_QREQ_FALLBACK_CREATE);
    r->active=1;return LIE_OK;
}
static lie_status pending_release(lie_cuda_qwen_serial_request *r,lie_error *e) {
    if(r->pending_grammar) {TRY(lie_grammar_constraint_release(r->input.sample.grammar,e));r->pending_grammar=0;}
    if(r->pending_probabilities) {TRY(lie_probabilities_release(r->input.sample.probabilities,e));r->pending_probabilities=0;}return LIE_OK;
}
static lie_status emit(void *arg,const int32_t *tokens,uint32_t count,uint32_t *stop,lie_error *e) {
    lie_cuda_qwen_serial_request *r=arg;if(!r->input.on_tokens) {*stop=0;return LIE_OK;}
    r->callback_active=1;r->enter=0;lie_status s=r->input.on_tokens(r->input.userdata,tokens,count,stop,e);
    r->enter=1;r->callback_active=0;return s;
}
static uint32_t eos(lie_cuda_qwen_serial_request *r) {
    const lie_qwen_mlx_config *c=r->owner->compute.c;for(uint32_t i=0;i<c->eos_count;++i)if((uint32_t)r->first==c->eos[i])return 1;return 0;
}
static lie_cuda_qwen_serial_cache_prompt prompt(lie_cuda_qwen_serial_request *r) {
    return (lie_cuda_qwen_serial_cache_prompt){1,sizeof(lie_cuda_qwen_serial_cache_prompt),r->rows,r->input.points_provided,r->input.point_count,r->tokens,r->points};
}
static lie_status progress(lie_cuda_qwen_serial_request *r,lie_error *e) {
    lie_cuda_qwen_serial *p=r->owner;
    if(r->phase==LIE_QREQ_FALLBACK_CREATE) {
        lie_cuda_qwen_serial_fallback_options o={1,sizeof(o),r->options.maximum_tokens};lie_cuda_qwen_serial_fallback *f=NULL;
        lie_status s=lie_cuda_qwen_serial_fallback_create(p,&o,&f,e);r->fallback=f;if(s!=LIE_OK)return s;r->phase=LIE_QREQ_FALLBACK_BEGIN;return LIE_OK;
    }
    if(r->phase==LIE_QREQ_FALLBACK_BEGIN) {
        lie_cuda_qwen_serial_fallback_request w={1,sizeof(w),r->rows,r->input.stop_eos,r->count,r->tokens,r->input.sample,emit,r};
        TRY(pending_release(r,e));TRY(lie_cuda_qwen_serial_fallback_begin(r->fallback,&w,e));r->phase=LIE_QREQ_FALLBACK;return LIE_OK;
    }
    if(r->phase==LIE_QREQ_FALLBACK) {
        if(r->fallback->phase!=LIE_QFB_DONE)return lie_cuda_qwen_serial_fallback_step(r->fallback,e);
        lie_cuda_qwen_serial_fallback_result v;TRY(lie_cuda_qwen_serial_fallback_result_get(r->fallback,&v,e));
        r->result=v;r->fallback_borrowed=1;r->phase=LIE_QREQ_DONE;r->active=0;return LIE_OK;
    }
    if(r->phase==LIE_QREQ_SAMPLE) {
        lie_cuda_qwen_serial_sample_options o=r->input.sample;lie_cuda_qwen_serial_sample *s=NULL;TRY(pending_release(r,e));
        lie_status q=lie_cuda_qwen_serial_sample_create(p,&o,&s,e);r->sample=s;if(q!=LIE_OK)return q;
        r->phase=p->options.resources.depth?LIE_QREQ_DRAFT:LIE_QREQ_DECODER;return LIE_OK;
    }
    if(r->phase==LIE_QREQ_DRAFT) {
        lie_cuda_qwen_serial_draft_options o={1,sizeof(o),r->options.confidence};lie_cuda_qwen_serial_draft *d=NULL;
        lie_status s=lie_cuda_qwen_serial_draft_create(p,&o,&d,e);r->draft=d;if(s!=LIE_OK)return s;r->phase=LIE_QREQ_DECODER;return LIE_OK;
    }
    if(r->phase==LIE_QREQ_DECODER) {
        uint32_t depth=p->options.resources.depth;lie_cuda_qwen_serial_decode_options o={1,sizeof(o),r->options.maximum_tokens,depth!=0,depth};
        lie_cuda_qwen_serial_decode *d=NULL;lie_status s=lie_cuda_qwen_serial_decode_create(p,&o,&d,e);r->decode=d;
        if(s!=LIE_OK)return s;
        r->phase=LIE_QREQ_SELECT;
        return LIE_OK;
    }
    if(r->phase==LIE_QREQ_SELECT) {
        lie_cuda_qwen_serial_cache_prompt w=prompt(r);TRY(lie_qser_cache_select(r->cache,&w,e));
        r->cached=r->cache->selected_hit==UINT32_MAX?0:r->cache->entries[r->cache->selected_hit].count;
        r->phase=LIE_QREQ_PREFILL_BEGIN;return LIE_OK;
    }
    if(r->phase==LIE_QREQ_PREFILL_BEGIN) {
        /* Original generate._resume is already done; _start_from, marker/stop
         * decisions, reset/restore, all prefill and first consumers are timed. */
        lie_cuda_qwen_serial_cache_prompt w=prompt(r);TRY(now(&r->start_ns,e));TRY(lie_qser_cache_begin_selected(r->cache,&w,e));
        r->phase=LIE_QREQ_PREFILL;return LIE_OK;
    }
    if(r->phase==LIE_QREQ_PREFILL) {
        if(r->cache->phase!=LIE_QSCACHE_READY)return lie_cuda_qwen_serial_cache_step(r->cache,e);
        r->phase=LIE_QREQ_FIRST_BEGIN;return LIE_OK;
    }
    if(r->phase==LIE_QREQ_FIRST_BEGIN) {TRY(lie_cuda_qwen_serial_sample_first(r->sample,r->cache,NULL,e));r->phase=LIE_QREQ_FIRST;return LIE_OK;}
    if(r->phase==LIE_QREQ_FIRST) {
        if(r->sample->phase!=LIE_QSS_DONE)return lie_cuda_qwen_serial_sample_step(r->sample,e);
        if(!r->sample->first || r->sample->kept!=1 || r->cache->phase!=LIE_QSCACHE_DONE)
            return fail(e,LIE_BACKEND_FAILED,"Original request lost its first token or final same-object remember");
        r->first=r->sample->picks[0];r->phase=LIE_QREQ_PREFILL_SYNC;return LIE_OK;
    }
    if(r->phase==LIE_QREQ_PREFILL_SYNC) {
        cudaError_t s=cudaDeviceSynchronize();if(s!=cudaSuccess)return fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(s));
        TRY(now(&r->end_ns,e));if(r->end_ns<r->start_ns)return fail(e,LIE_BACKEND_FAILED,"Original request prefill clock moved backwards");
        r->result=(lie_cuda_qwen_serial_request_result){.token_count=1,.tokens=&r->first,.cached=r->cached,.drafts=1,
            .prefill_seconds=(double)(r->end_ns-r->start_ns)*1e-9};r->phase=LIE_QREQ_EMIT_FIRST;return LIE_OK;
    }
    if(r->phase==LIE_QREQ_EMIT_FIRST) {
        uint32_t stop=0;const int32_t first=r->first;TRY(emit(r,&first,1,&stop,e));
        if(stop>1)return fail(e,LIE_INVALID,"Original first-token callback stop must be zero or one");
        r->result.callback_stopped=stop;
        if(stop || (r->input.stop_eos && eos(r)) || r->count<=1) {
            TRY(lie_qser_first_finish(p,e));r->phase=LIE_QREQ_DONE;r->active=0;return LIE_OK;
        }
        r->phase=LIE_QREQ_DECODE_BEGIN;return LIE_OK;
    }
    if(r->phase==LIE_QREQ_DECODE_BEGIN) {
        lie_cuda_qwen_serial_decode_request w={1,sizeof(w),r->count,r->input.stop_eos,emit,r};TRY(lie_cuda_qwen_serial_decode_begin(r->decode,&w,e));
        r->phase=LIE_QREQ_DECODE;return LIE_OK;
    }
    if(r->phase==LIE_QREQ_DECODE) {
        if(r->decode->phase!=LIE_QDEC_DONE)return lie_cuda_qwen_serial_decode_step(r->decode,e);
        lie_cuda_qwen_serial_decode_result v;TRY(lie_cuda_qwen_serial_decode_result_get(r->decode,&v,e));
        r->decode_borrowed=1;r->result.has_decode=1;r->result.decode=v;r->result.tokens=v.tokens;r->result.token_count=v.token_count;
        r->result.callback_stopped=v.callback_stopped;r->phase=LIE_QREQ_DONE;r->active=0;return LIE_OK;
    }
    return LIE_OK;
}
lie_status lie_cuda_qwen_serial_request_step(lie_cuda_qwen_serial_request *r,lie_error *e) {
    TRY(checked(r,0,e));r->enter=1;lie_status s=progress(r,e);r->enter=0;return s==LIE_OK?s:poison(r,s);
}
lie_status lie_cuda_qwen_serial_request_result_get(lie_cuda_qwen_serial_request *r,lie_cuda_qwen_serial_request_result *out,lie_error *e) {
    TRY(checked(r,0,e));
    if(r->phase!=LIE_QREQ_DONE || r->borrowed || !lie_qser_destination(r->owner,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_request_result)))
        return fail(e,LIE_INVALID,"Original request result is unfinished, borrowed or aliased");
    *out=r->result;r->borrowed=1;return LIE_OK;
}
static lie_status release_owned(lie_cuda_qwen_serial_request *r,lie_error *e) {
    TRY(foreign(r,e));
    if(r->fallback_borrowed) {TRY(lie_cuda_qwen_serial_fallback_release(r->fallback,e));r->fallback_borrowed=0;}
    if(r->decode_borrowed) {TRY(lie_cuda_qwen_serial_decode_release(r->decode,e));r->decode_borrowed=0;}
    lie_cuda_qwen_serial_decode *d=r->decode;lie_status s=lie_cuda_qwen_serial_decode_close(&d,e);r->decode=d;TRY(s);
    if(r->draft && r->draft->source_pending && r->phase!=LIE_QREQ_FAILED)TRY(lie_qser_draft_tail_detach(r->draft,e));
    lie_cuda_qwen_serial_draft *dd=r->draft;s=lie_cuda_qwen_serial_draft_close(&dd,e);r->draft=dd;TRY(s);
    lie_cuda_qwen_serial_sample *q=r->sample;s=lie_cuda_qwen_serial_sample_close(&q,e);r->sample=q;TRY(s);
    if(r->cache && r->cache->phase==LIE_QSCACHE_DONE)TRY(lie_cuda_qwen_serial_cache_release(r->cache,e));
    TRY(pending_release(r,e));return LIE_OK;
}
lie_status lie_cuda_qwen_serial_request_release(lie_cuda_qwen_serial_request *r,lie_error *e) {
    TRY(checked(r,1,e));
    if(r->phase!=LIE_QREQ_DONE && !(r->phase==LIE_QREQ_FAILED && r->borrowed))return fail(e,LIE_INVALID,"Original request has no releasable result");
    r->borrowed=0;if(r->phase==LIE_QREQ_FAILED)return LIE_OK;
    r->enter=1;lie_status s=release_owned(r,e);r->enter=0;if(s!=LIE_OK)return s;r->phase=LIE_QREQ_IDLE;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_request_snapshot(lie_cuda_qwen_serial_request *r,lie_cuda_qwen_serial_request_status *out,lie_error *e) {
    TRY(checked(r,1,e));lie_cuda_qwen_serial *p=state(r);
    if(!lie_qser_destination(r->owner,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_request_status)))return fail(e,LIE_INVALID,"Invalid original request status destination");
    lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(p->compute.completion,&cs,e));
    *out=(lie_cuda_qwen_serial_request_status){.phase=r->owner->phase==LIE_QSER_FAILED?LIE_QREQ_FAILED:r->phase,
        .rows=r->rows,.count=r->count,.drafts=r->input.drafts,.cached=r->cached,.borrowed=r->borrowed,
        .poll_required=p->phase==LIE_QSER_STAGE || p->mtp_phase==LIE_QSER_MTP_STAGE,
        .io_pending=p->compute.batch[0].io_active+p->compute.batch[1].io_active,.completion_pending=cs.phase==LIE_CUDA_COMPLETION_ARMED,
        .callback_active=r->callback_active,.closing=r->closing,.tail_pending=r->owner->tail_pending,
        .io_waiting=p->phase==LIE_QSER_PLE,
        .position=p->compute.positions[0],
        .lazy_twin=r->fallback && r->fallback->twin,.metadata_bytes=r->own.metadata};return LIE_OK;
}
int lie_cuda_qwen_serial_request_fd(const lie_cuda_qwen_serial_request *r,uint32_t io,uint32_t kind) {
    if(!r)return -1;
    return lie_cuda_qwen_serial_fd(!r->input.drafts && r->fallback && r->fallback->twin?r->fallback->twin:r->owner,io,kind);
}
static lie_status abort_owned(lie_cuda_qwen_serial_request *r,lie_error *e) {
    TRY(foreign(r,e));
    if(r->fallback && (r->fallback->phase!=LIE_QFB_IDLE || (r->fallback->twin && r->fallback->twin->phase==LIE_QSER_FAILED)))
        TRY(lie_cuda_qwen_serial_fallback_abort(r->fallback,e));
    if(r->decode && (r->decode->phase!=LIE_QDEC_IDLE || r->owner->decode_active))TRY(lie_cuda_qwen_serial_decode_abort(r->decode,e));
    if(r->sample && !r->sample->aborted)TRY(lie_cuda_qwen_serial_sample_abort(r->sample,e));
    /* An idle draft profile cannot abort while the first-token producer still
     * owns prefill/cache advancement. Retire that exact producer first. */
    if(r->cache && (r->owner->cache_active || r->owner->prefill_active))TRY(lie_cuda_qwen_serial_cache_abort(r->cache,e));
    if(r->draft && !r->draft->aborted)TRY(lie_cuda_qwen_serial_draft_abort(r->draft,e));
    if(r->cache) {if(r->cache->phase!=LIE_QSCACHE_FAILED)TRY(lie_cuda_qwen_serial_cache_abort(r->cache,e));}
    else TRY(lie_cuda_qwen_serial_abort(r->owner,e));
    r->aborted=1;r->phase=LIE_QREQ_FAILED;r->active=0;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_request_abort(lie_cuda_qwen_serial_request *r,lie_error *e) {
    TRY(checked(r,1,e));r->enter=1;lie_status s=abort_owned(r,e);r->enter=0;return s;
}
lie_status lie_cuda_qwen_serial_request_close(lie_cuda_qwen_serial_request **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing original request handle");
    lie_cuda_qwen_serial_request *r=*out;
    if(!r)return LIE_OK;
    TRY(checked(r,1,e));
    if(!lie_qser_destination(r->owner,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_request *)) || r->borrowed ||
       (r->phase!=LIE_QREQ_IDLE && r->phase!=LIE_QREQ_DONE && r->phase!=LIE_QREQ_FAILED))
        return fail(e,LIE_INVALID,"Original request close retains active work or a HOST result loan");
    if((r->phase==LIE_QREQ_FAILED || r->owner->phase==LIE_QSER_FAILED) && !r->aborted)TRY(lie_cuda_qwen_serial_request_abort(r,e));
    r->enter=1;lie_status s=release_owned(r,e);r->enter=0;if(s!=LIE_OK)return s;r->closing=1;r->enter=1;
    lie_cuda_qwen_serial_fallback *f=r->fallback;s=lie_cuda_qwen_serial_fallback_close(&f,e);r->fallback=f;
    if(s==LIE_OK) {lie_cuda_qwen_serial_cache *c=r->cache;s=lie_cuda_qwen_serial_cache_close(&c,e);r->cache=c;}
    r->enter=0;if(s!=LIE_OK)return s;lie_qser_unreserve(r->owner,&r->own);r->owner->request=NULL;free(r);*out=NULL;return LIE_OK;
}
