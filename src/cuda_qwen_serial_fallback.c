/* SPDX-License-Identifier: MIT */
/* Original FlashNextEngine._serial and lazy Engine.twin, not Multi Stream. */
#define _POSIX_C_SOURCE 200809L
#include "cuda_qwen_serial_internal.h"
#include <cuda_runtime_api.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static lie_status cuda_result(cudaError_t r,lie_error *e) {return r==cudaSuccess?LIE_OK:fail(e,LIE_BACKEND_FAILED,cudaGetErrorString(r));}
static int overlap(const void *a,uint64_t n,const void *b,uint64_t m) {if(!a || !b || !n || !m)return 0;uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return x<=y?y-x<n:x-y<m;}
static lie_status now(uint64_t *out,lie_error *e) {
    struct timespec t;
    if(clock_gettime(CLOCK_MONOTONIC,&t)!=0 || t.tv_sec<0 || (uint64_t)t.tv_sec>(UINT64_MAX-(uint64_t)t.tv_nsec)/UINT64_C(1000000000))
        return fail(e,LIE_BACKEND_FAILED,"Cannot read original serial request prefill clock");
    *out=(uint64_t)t.tv_sec*UINT64_C(1000000000)+(uint64_t)t.tv_nsec;return LIE_OK;
}
static lie_status checked(lie_cuda_qwen_serial_fallback *f,uint32_t failed,lie_error *e) {
    if(!f || !f->primary)return fail(e,LIE_INVALID,"Missing original serial fallback owner");
    TRY(lie_qser_owner(f->primary,1,e));
    if(f->primary->fallback!=f || f->enter || f->callback_active)
        return fail(e,LIE_INVALID,"Original serial fallback is detached or reentered");
    if(!failed) {
        lie_cuda_qwen_serial *p=f->twin?f->twin:f->primary;
        f->enter=1;p->sample_enter=p->sample_active && p->sample==f->sample;
        p->prefill_enter=p->prefill_active && p->prefill==f->prefill;p->decode_enter=p->decode_active && p->decode==f->decode;
        lie_status r=lie_qser_owner(p,0,e);f->enter=p->sample_enter=p->prefill_enter=p->decode_enter=0;if(r!=LIE_OK)return r;
        if(f->phase==LIE_QFB_FAILED || f->closing)return fail(e,LIE_BACKEND_FAILED,"Original serial fallback is poisoned or closing");
    }
    return LIE_OK;
}
static lie_status poison(lie_cuda_qwen_serial_fallback *f,lie_status r) {f->phase=LIE_QFB_FAILED;return lie_qser_poison(f->twin?f->twin:f->primary,r);}
static uint32_t eos(lie_cuda_qwen_serial_fallback *f) {
    for(uint32_t i=0;i<f->primary->compute.c->eos_count;++i)if((uint32_t)f->first==f->primary->compute.c->eos[i])return 1;
    return 0;
}
lie_status lie_cuda_qwen_serial_fallback_create(lie_cuda_qwen_serial *p,const lie_cuda_qwen_serial_fallback_options *o,
    lie_cuda_qwen_serial_fallback **out,lie_error *e) {
    TRY(lie_qser_owner(p,0,e));
    if(p->parent || p->fallback || p->prompt_warm || p->warm_active || p->output_borrowed || p->finish_queued ||
       p->mtp_phase!=LIE_QSER_MTP_IDLE || (p->phase!=LIE_QSER_IDLE && p->phase!=LIE_QSER_COMMITTED) ||
       !lie_qser_destination(p,o,sizeof(*o),_Alignof(lie_cuda_qwen_serial_fallback_options)) || o->abi_version!=1 || o->struct_bytes!=sizeof(*o) ||
       !o->maximum_tokens || o->maximum_tokens>p->options.resources.capacity || o->maximum_tokens>UINT32_MAX-16 ||
       !lie_qser_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_fallback *)) || *out || overlap(o,sizeof(*o),out,sizeof(*out)))
        return fail(e,LIE_INVALID,"Invalid original serial fallback construction or retained primary");
    lie_qss_reservation held={0,0,sizeof(lie_cuda_qwen_serial_fallback)+(uint64_t)p->options.resources.capacity*4};
    if(held.metadata>SIZE_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original fallback prompt storage exceeds HOST addressability");
    TRY(lie_qser_reserve(p,held,e));lie_cuda_qwen_serial_fallback *f=calloc(1,(size_t)held.metadata);
    if(!f) {lie_qser_unreserve(p,&held);return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original serial fallback metadata");}
    f->primary=p;f->options=*o;f->own=held;f->tokens=(int32_t *)(f+1);f->phase=LIE_QFB_IDLE;p->fallback=f;*out=f;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_fallback_begin(lie_cuda_qwen_serial_fallback *f,const lie_cuda_qwen_serial_fallback_request *r,lie_error *e) {
    TRY(checked(f,0,e));lie_cuda_qwen_serial *p=f->primary;
    if(f->phase!=LIE_QFB_IDLE || f->borrowed || f->sample || f->prefill || f->decode ||
       !lie_qser_destination(p,r,sizeof(*r),_Alignof(lie_cuda_qwen_serial_fallback_request)) || r->abi_version!=1 || r->struct_bytes!=sizeof(*r) ||
       !r->rows || r->rows>p->options.resources.capacity || r->stop_eos>1 ||
       r->sample.abi_version!=1 || r->sample.struct_bytes!=sizeof(r->sample) || (r->sample.grammar && r->sample.probabilities) ||
       (!!r->sample.probabilities!=!!r->sample.logprob_lse) ||
       !lie_qser_destination(p,r->tokens,(size_t)r->rows*4,_Alignof(int32_t)))
        return fail(e,LIE_INVALID,"Invalid original no-draft request or retained result/consumers");
    uint64_t used=(uint64_t)r->rows+p->options.resources.depth+1;
    if(used>=p->options.resources.capacity)return fail(e,LIE_RESOURCE_LIMIT,"Original prompt leaves no reply room after speculative reserve");
    uint64_t room=p->options.resources.capacity-used;
    uint64_t count=r->maximum_tokens<1?1:(uint64_t)r->maximum_tokens;if(count>room)count=room;
    if(count>f->options.maximum_tokens)return fail(e,LIE_RESOURCE_LIMIT,"Original limited reply exceeds admitted fallback output metadata");
    for(uint32_t i=0;i<r->rows;++i)if(r->tokens[i]<0 || (uint32_t)r->tokens[i]>=p->compute.c->vocab)
        return fail(e,LIE_INVALID,"Original no-draft prompt contains an invalid physical token");
    if(p->resources->active)return fail(e,LIE_INVALID,"Original fallback admission retains another State's scratch");
    lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(p->compute.completion,&cs,e));
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original fallback admission retains a foreign completion");
    if(r->sample.grammar) {
        lie_grammar_constraint_status g;TRY(lie_grammar_constraint_snapshot(r->sample.grammar,&g,e));
        if(g.failed || g.vocabulary!=p->compute.c->vocab || g.maximum_rows<p->options.resources.depth+1 || g.windows || g.advanced_tokens || g.holds)
            return fail(e,LIE_INVALID,"Original fallback requires a fresh exclusive reply grammar");
    }
    if(r->sample.probabilities) {uint32_t vocab;TRY(lie_probabilities_vocabulary(r->sample.probabilities,&vocab,e));
        if(vocab!=p->compute.c->vocab)return fail(e,LIE_INVALID,"Original fallback probabilities differ from model vocabulary");}
    /* Keep the actual reply alive while this accepted request is awaiting its
     * first SDK/profile step. Transfer the hold atomically on the creator's
     * bounded step before the main consumer takes its own fresh hold. */
    if(r->sample.grammar) {TRY(lie_grammar_constraint_hold(r->sample.grammar,e));f->pending_grammar=1;}
    if(r->sample.probabilities) {TRY(lie_probabilities_hold(r->sample.probabilities,e));f->pending_probabilities=1;}
    f->request=*r;f->request.tokens=NULL;memcpy(f->tokens,r->tokens,(size_t)r->rows*4);f->rows=r->rows;f->count=(uint32_t)count;
    f->first=0;f->callback_stopped=f->has_decode=f->decode_borrowed=f->aborted=0;f->decoded=(lie_cuda_qwen_serial_decode_result){0};
    f->start_ns=f->end_ns=0;f->phase=f->twin?LIE_QFB_SAMPLE:LIE_QFB_TWIN;f->active=1;return LIE_OK;
}
static lie_status emit(void *arg,const int32_t *tokens,uint32_t count,uint32_t *stop,lie_error *e) {
    lie_cuda_qwen_serial_fallback *f=arg;
    if(!f->request.on_tokens) {*stop=0;return LIE_OK;}
    f->callback_active=1;f->enter=0;
    lie_status r=f->request.on_tokens(f->request.userdata,tokens,count,stop,e);
    f->enter=1;f->callback_active=0;return r;
}
static lie_status progress(lie_cuda_qwen_serial_fallback *f,lie_error *e) {
    if(f->phase==LIE_QFB_TWIN) {
        /* Original self.serial is made on first use, outside prefill timing.
         * It has its own State and retains the primary's exact scratch/weights. */
        lie_cuda_qwen_serial *p=NULL;lie_status r=lie_cuda_qwen_serial_twin(f->primary,&p,e);f->twin=p;
        if(p)p->fallback=f;
        if(r!=LIE_OK)return r;
        f->phase=LIE_QFB_SAMPLE;
        return LIE_OK;
    }
    lie_cuda_qwen_serial *p=f->twin;
    if(f->phase==LIE_QFB_SAMPLE) {
        lie_cuda_qwen_serial_sample_options o=f->request.sample;lie_cuda_qwen_serial_sample *s=NULL;
        if(f->pending_grammar) {TRY(lie_grammar_constraint_release(o.grammar,e));f->pending_grammar=0;}
        if(f->pending_probabilities) {TRY(lie_probabilities_release(o.probabilities,e));f->pending_probabilities=0;}
        lie_status r=lie_cuda_qwen_serial_sample_create(p,&o,&s,e);f->sample=s;
        if(r!=LIE_OK)return r;
        f->phase=LIE_QFB_DECODER;
        return LIE_OK;
    }
    if(f->phase==LIE_QFB_DECODER) {
        lie_cuda_qwen_serial_decode_options o={1,sizeof(o),f->options.maximum_tokens,0,0};lie_cuda_qwen_serial_decode *d=NULL;
        lie_status r=lie_cuda_qwen_serial_decode_create(p,&o,&d,e);f->decode=d;
        if(r!=LIE_OK)return r;
        f->phase=LIE_QFB_PREFILL_BEGIN;
        return LIE_OK;
    }
    if(f->phase==LIE_QFB_PREFILL_BEGIN) {
        TRY(now(&f->start_ns,e));
        /* Original _serial prefill is FRESH, mtp=False, without resume/keep/
         * stops/callback/cache. The actual reply grammar/capture are preserved. */
        lie_cuda_qwen_serial_prefill_options o={.abi_version=1,.struct_bytes=sizeof(o),.rows=f->rows,.tokens=f->tokens};
        lie_cuda_qwen_serial_prefill *q=NULL;lie_status r=lie_cuda_qwen_serial_prefill_begin(p,&o,&q,e);f->prefill=q;
        if(r!=LIE_OK)return r;
        f->phase=LIE_QFB_PREFILL;
        return LIE_OK;
    }
    if(f->phase==LIE_QFB_PREFILL) {
        if(f->prefill->phase!=LIE_QPREF_READY)return lie_cuda_qwen_serial_prefill_step(f->prefill,e);
        f->phase=LIE_QFB_FIRST_BEGIN;return LIE_OK;
    }
    if(f->phase==LIE_QFB_FIRST_BEGIN) {
        TRY(lie_cuda_qwen_serial_sample_first(f->sample,NULL,f->prefill,e));f->phase=LIE_QFB_FIRST;return LIE_OK;
    }
    if(f->phase==LIE_QFB_FIRST) {
        if(f->sample->phase!=LIE_QSS_DONE)return lie_cuda_qwen_serial_sample_step(f->sample,e);
        if(!f->sample->first || f->sample->kept!=1)return fail(e,LIE_BACKEND_FAILED,"Original serial prefill lost its first sampled token");
        f->first=f->sample->picks[0];f->phase=LIE_QFB_PREFILL_SYNC;return LIE_OK;
    }
    if(f->phase==LIE_QFB_PREFILL_SYNC) {
        TRY(cuda_result(cudaDeviceSynchronize(),e));TRY(now(&f->end_ns,e));
        if(f->end_ns<f->start_ns)return fail(e,LIE_BACKEND_FAILED,"Original fallback prefill clock moved backwards");
        f->phase=LIE_QFB_EMIT_FIRST;return LIE_OK;
    }
    if(f->phase==LIE_QFB_EMIT_FIRST) {
        uint32_t stop=0;const int32_t first=f->first;TRY(emit(f,&first,1,&stop,e));
        if(stop>1)return fail(e,LIE_INVALID,"Original first-token callback stop must be zero or one");
        f->callback_stopped=stop;
        if(stop || (f->request.stop_eos && eos(f)) || f->count<=1) {
            TRY(lie_qser_first_finish(p,e));f->phase=LIE_QFB_DONE;f->active=0;return LIE_OK;
        }
        f->phase=LIE_QFB_DECODE_BEGIN;return LIE_OK;
    }
    if(f->phase==LIE_QFB_DECODE_BEGIN) {
        lie_cuda_qwen_serial_decode_request r={1,sizeof(r),f->count,f->request.stop_eos,emit,f};
        TRY(lie_cuda_qwen_serial_decode_begin(f->decode,&r,e));f->phase=LIE_QFB_DECODE;return LIE_OK;
    }
    if(f->phase==LIE_QFB_DECODE) {
        if(f->decode->phase!=LIE_QDEC_DONE)return lie_cuda_qwen_serial_decode_step(f->decode,e);
        lie_cuda_qwen_serial_decode_result r;TRY(lie_cuda_qwen_serial_decode_result_get(f->decode,&r,e));
        f->decoded=r;f->decode_borrowed=f->has_decode=1;f->callback_stopped=r.callback_stopped;
        f->phase=LIE_QFB_DONE;f->active=0;return LIE_OK;
    }
    return LIE_OK;
}
lie_status lie_cuda_qwen_serial_fallback_step(lie_cuda_qwen_serial_fallback *f,lie_error *e) {
    TRY(checked(f,0,e));f->enter=1;lie_status r=progress(f,e);f->enter=0;return r==LIE_OK?r:poison(f,r);
}
lie_status lie_cuda_qwen_serial_fallback_result_get(lie_cuda_qwen_serial_fallback *f,lie_cuda_qwen_serial_fallback_result *out,lie_error *e) {
    TRY(checked(f,0,e));
    if(f->phase!=LIE_QFB_DONE || f->borrowed || !lie_qser_destination(f->primary,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_fallback_result)))
        return fail(e,LIE_INVALID,"Original fallback result is unfinished, borrowed or aliased");
    *out=(lie_cuda_qwen_serial_fallback_result){.token_count=f->has_decode?f->decoded.token_count:1,.tokens=f->has_decode?f->decoded.tokens:&f->first,
        .cached=0,.drafts=0,.has_decode=f->has_decode,.callback_stopped=f->callback_stopped,
        .prefill_seconds=(double)(f->end_ns-f->start_ns)*1e-9,.decode=f->decoded};f->borrowed=1;return LIE_OK;
}
static lie_status release_owned(lie_cuda_qwen_serial_fallback *f,lie_error *e) {
    if(f->decode_borrowed) {TRY(lie_cuda_qwen_serial_decode_release(f->decode,e));f->decode_borrowed=0;}
    lie_cuda_qwen_serial_decode *d=f->decode;lie_status r=lie_cuda_qwen_serial_decode_close(&d,e);f->decode=d;TRY(r);
    lie_cuda_qwen_serial_sample *s=f->sample;r=lie_cuda_qwen_serial_sample_close(&s,e);f->sample=s;TRY(r);
    lie_cuda_qwen_serial_prefill *p=f->prefill;r=lie_cuda_qwen_serial_prefill_close(&p,e);f->prefill=p;TRY(r);
    if(f->pending_grammar) {TRY(lie_grammar_constraint_release(f->request.sample.grammar,e));f->pending_grammar=0;}
    if(f->pending_probabilities) {TRY(lie_probabilities_release(f->request.sample.probabilities,e));f->pending_probabilities=0;}
    return LIE_OK;
}
lie_status lie_cuda_qwen_serial_fallback_release(lie_cuda_qwen_serial_fallback *f,lie_error *e) {
    TRY(checked(f,1,e));
    if(f->phase!=LIE_QFB_DONE && !(f->phase==LIE_QFB_FAILED && f->borrowed))return fail(e,LIE_INVALID,"Original fallback result is not releasable");
    f->borrowed=0;if(f->phase==LIE_QFB_FAILED)return LIE_OK;
    f->enter=1;lie_status r=release_owned(f,e);f->enter=0;if(r!=LIE_OK)return r;
    f->phase=LIE_QFB_IDLE;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_fallback_snapshot(lie_cuda_qwen_serial_fallback *f,lie_cuda_qwen_serial_fallback_status *out,lie_error *e) {
    TRY(checked(f,1,e));lie_cuda_qwen_serial *p=f->twin?f->twin:f->primary;
    if(!lie_qser_destination(f->primary,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_fallback_status)))return fail(e,LIE_INVALID,"Invalid original fallback status destination");
    lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(p->compute.completion,&cs,e));
    *out=(lie_cuda_qwen_serial_fallback_status){.phase=p->phase==LIE_QSER_FAILED?LIE_QFB_FAILED:f->phase,.twin=f->twin!=NULL,
        .rows=f->rows,.count=f->count,.borrowed=f->borrowed,.poll_required=p->phase==LIE_QSER_STAGE,
        .io_pending=p->compute.batch[0].io_active+p->compute.batch[1].io_active,.completion_pending=cs.phase==LIE_CUDA_COMPLETION_ARMED,
        .callback_active=f->callback_active,.closing=f->closing,.metadata_bytes=f->own.metadata};return LIE_OK;
}
int lie_cuda_qwen_serial_fallback_fd(const lie_cuda_qwen_serial_fallback *f,uint32_t io,uint32_t kind) {
    return f?lie_cuda_qwen_serial_fd(f->twin?f->twin:f->primary,io,kind):-1;
}
static lie_status abort_owned(lie_cuda_qwen_serial_fallback *f,lie_error *e) {
    lie_cuda_qwen_serial *p=f->twin;
    if(!p) {f->aborted=1;f->phase=LIE_QFB_FAILED;f->active=0;return LIE_OK;}
    if(p->sample!=f->sample || p->prefill!=f->prefill || p->decode!=f->decode || p->cache || p->draft || p->prompt_warm ||
       (f->primary->resources->active && f->primary->resources->active!=p->resources))
        return fail(e,LIE_INVALID,"Original fallback teardown refuses foreign consumers/scratch");
    if(f->decode && (f->decode->phase!=LIE_QDEC_IDLE || p->decode_active))TRY(lie_cuda_qwen_serial_decode_abort(f->decode,e));
    if(f->sample)TRY(lie_cuda_qwen_serial_sample_abort(f->sample,e));
    if(f->prefill)TRY(lie_cuda_qwen_serial_prefill_abort(f->prefill,e));
    TRY(lie_cuda_qwen_serial_abort(p,e));f->aborted=1;f->phase=LIE_QFB_FAILED;f->active=0;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_fallback_abort(lie_cuda_qwen_serial_fallback *f,lie_error *e) {
    TRY(checked(f,1,e));f->enter=1;lie_status r=abort_owned(f,e);f->enter=0;return r;
}
lie_status lie_cuda_qwen_serial_fallback_close(lie_cuda_qwen_serial_fallback **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing original fallback handle");
    lie_cuda_qwen_serial_fallback *f=*out;
    if(!f)return LIE_OK;
    TRY(checked(f,1,e));
    if(!lie_qser_destination(f->primary,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_fallback *)) || f->borrowed ||
       (f->phase!=LIE_QFB_IDLE && f->phase!=LIE_QFB_DONE && f->phase!=LIE_QFB_FAILED))
        return fail(e,LIE_INVALID,"Original fallback close retains a request or HOST result loan");
    if((f->phase==LIE_QFB_FAILED || (f->twin && f->twin->phase==LIE_QSER_FAILED)) && !f->aborted)TRY(lie_cuda_qwen_serial_fallback_abort(f,e));
    f->enter=1;lie_status r=release_owned(f,e);f->enter=0;if(r!=LIE_OK)return r;
    f->closing=1;f->enter=1;
    if(f->twin) {
        lie_cuda_qwen_serial *p=f->twin;p->fallback=NULL;r=lie_cuda_qwen_serial_close(&p,e);f->twin=p;
        if(p)p->fallback=f;
    }
    f->enter=0;if(r!=LIE_OK)return r;
    lie_qser_unreserve(f->primary,&f->own);f->primary->fallback=NULL;free(f);*out=NULL;return LIE_OK;
}
