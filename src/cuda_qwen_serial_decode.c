/* SPDX-License-Identifier: MIT */
/* Original TensorFold serial_decode/mtp_decode control and timing boundaries. */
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
static lie_cuda_qwen_serial_resources *family(lie_cuda_qwen_serial *p) {return p->resources->parent?p->resources->parent:p->resources;}
static lie_status checked(lie_cuda_qwen_serial_decode *d,uint32_t failed,lie_error *e) {
    if(!d || !d->owner)return fail(e,LIE_INVALID,"Missing original serial decode owner");
    lie_cuda_qwen_serial *p=d->owner;
    TRY(lie_qser_owner(p,1,e));
    if(p->decode!=d || p->decode_enter || d->callback_active)return fail(e,LIE_INVALID,"Original serial decode is detached or reentered");
    p->decode_enter=1;p->sample_enter=p->sample_active && d->main_owned;p->draft_enter=p->draft_active && d->draft_owned;
    lie_status r=lie_qser_owner(p,failed,e);p->decode_enter=p->sample_enter=p->draft_enter=0;if(r!=LIE_OK)return r;
    if(!failed && (d->phase==LIE_QDEC_FAILED || d->closing))return fail(e,LIE_BACKEND_FAILED,"Original serial decode is poisoned or closing");
    return LIE_OK;
}
static lie_status poison(lie_cuda_qwen_serial_decode *d,lie_status r) {d->phase=LIE_QDEC_FAILED;return lie_qser_poison(d->owner,r);}
static lie_status now(uint64_t *out,lie_error *e) {
    struct timespec t;
    if(clock_gettime(CLOCK_MONOTONIC,&t)!=0 || t.tv_sec<0 || (uint64_t)t.tv_sec>(UINT64_MAX-(uint64_t)t.tv_nsec)/UINT64_C(1000000000))
        return fail(e,LIE_BACKEND_FAILED,"Cannot read the original serial decode monotonic clock");
    *out=(uint64_t)t.tv_sec*UINT64_C(1000000000)+(uint64_t)t.tv_nsec;return LIE_OK;
}
static uint32_t eos(lie_cuda_qwen_serial_decode *d,int32_t token) {
    const lie_qwen_mlx_config *c=d->owner->compute.c;
    for(uint32_t i=0;i<c->eos_count;++i)if((uint32_t)token==c->eos[i])return 1;
    return 0;
}
static uint32_t stopped(lie_cuda_qwen_serial_decode *d) {
    return d->token_count>=d->request.count || (d->request.stop_eos && eos(d,d->tokens[d->token_count-1]));
}
lie_status lie_cuda_qwen_serial_decode_create(lie_cuda_qwen_serial *p,const lie_cuda_qwen_serial_decode_options *o,
    lie_cuda_qwen_serial_decode **out,lie_error *e) {
    TRY(lie_qser_owner(p,0,e));
    if(p->decode || !p->sample || p->sample->closing || (p->sample->phase!=LIE_QSS_IDLE && p->sample->phase!=LIE_QSS_DONE) || p->sample->borrowed ||
       p->sample_active || p->prefill_active || p->cache_active || p->warm_active || p->output_borrowed || p->finish_queued ||
       p->mtp_phase!=LIE_QSER_MTP_IDLE || (p->phase!=LIE_QSER_IDLE && p->phase!=LIE_QSER_COMMITTED) ||
       !lie_qser_destination(p,o,sizeof(*o),_Alignof(lie_cuda_qwen_serial_decode_options)) || o->abi_version!=1 || o->struct_bytes!=sizeof(*o) ||
       !o->maximum_tokens || o->maximum_tokens>p->options.resources.capacity || o->maximum_tokens>UINT32_MAX-16 ||
       o->mtp>1 || o->depth>p->options.resources.depth || (!o->mtp && o->depth) ||
       p->sample->decode_holds==UINT32_MAX ||
       (o->mtp && (!p->draft || p->draft->closing || p->draft->phase!=LIE_QSD_IDLE || p->draft->borrowed || p->draft->source_pending ||
                   p->draft->decode_holds==UINT32_MAX || p->draft->main!=p->sample)) ||
       !lie_qser_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_decode *)) || *out || overlap(o,sizeof(*o),out,sizeof(*out)))
        return fail(e,LIE_INVALID,"Invalid original serial decode construction or retained consumers");
    if(family(p)->active && family(p)->active!=p->resources)return fail(e,LIE_INVALID,"Original decode construction refuses another State's scratch");
    lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(p->compute.completion,&cs,e));
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original decode construction requires retired completion");
    uint32_t capacity=o->maximum_tokens+16;
    uint64_t bytes=sizeof(lie_cuda_qwen_serial_decode)+(uint64_t)capacity*4+(uint64_t)(o->maximum_tokens-1)*8;
    if(bytes>SIZE_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original decode metadata exceeds HOST addressability");
    lie_qss_reservation held={0,0,bytes};TRY(lie_qser_reserve(p,held,e));
    lie_cuda_qwen_serial_decode *d=calloc(1,(size_t)bytes);
    if(!d) {lie_qser_unreserve(p,&held);return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original serial decode metadata");}
    d->owner=p;d->main=p->sample;d->draft=o->mtp?p->draft:NULL;d->options=*o;d->own=held;d->token_capacity=capacity;
    d->tokens=(int32_t *)(d+1);d->keeps=(uint32_t *)(d->tokens+capacity);d->widths=d->keeps+o->maximum_tokens-1;
    ++d->main->decode_holds;if(d->draft)++d->draft->decode_holds;d->held=1;d->phase=LIE_QDEC_IDLE;p->decode=d;*out=d;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_decode_begin(lie_cuda_qwen_serial_decode *d,const lie_cuda_qwen_serial_decode_request *r,lie_error *e) {
    TRY(checked(d,0,e));lie_cuda_qwen_serial *p=d->owner;lie_cuda_qwen_serial_sample *s=d->main;
    if(d->phase!=LIE_QDEC_IDLE || d->borrowed || p->sample!=s || s->phase!=LIE_QSS_DONE || !s->first || s->kept!=1 || s->borrowed ||
       p->sample_active || p->draft_active || p->cache_active || p->prefill_active || p->warm_active || p->output_borrowed || p->finish_queued ||
       p->mtp_phase!=LIE_QSER_MTP_IDLE || (p->phase!=LIE_QSER_IDLE && p->phase!=LIE_QSER_COMMITTED) ||
       (d->draft && (p->draft!=d->draft || d->draft->phase!=LIE_QSD_IDLE || d->draft->borrowed)) ||
       !lie_qser_destination(p,r,sizeof(*r),_Alignof(lie_cuda_qwen_serial_decode_request)) || r->abi_version!=1 || r->struct_bytes!=sizeof(*r) ||
       !r->count || r->count>d->options.maximum_tokens || r->stop_eos>1 || s->picks[0]<0 || (uint32_t)s->picks[0]>=p->compute.c->vocab ||
       (family(p)->active && family(p)->active!=p->resources))
        return fail(e,LIE_INVALID,"Original decode requires this State's current unborrowed first-token result");
    lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(p->compute.completion,&cs,e));
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original decode requires retired first-token completion");
    /* A previous post-timer absorb may retain its source. The ACTUAL new first
     * sampler/capture point covers it; observe it without another event/wait. */
    if(d->draft && d->draft->source_pending) {
        uint32_t ready=0;p->decode_enter=1;lie_status z=lie_cuda_qwen_serial_draft_source_retire(d->draft,s->point,&ready,e);p->decode_enter=0;
        if(z!=LIE_OK)return z;
        if(!ready)return fail(e,LIE_INVALID,"Original previous absorb still retains its source");
    }
    d->request=*r;d->tokens[0]=s->picks[0];d->token_count=1;d->rounds=0;d->drafted=d->accepted=0;
    d->position0=p->compute.positions[0];d->committed_count=d->unabsorbed=d->proposal_count=0;d->callback_stopped=0;
    d->main_owned=d->draft_owned=d->draft_loan=d->source_owned=d->end_queued=d->end_owned=0;
    d->start_ns=d->end_ns=0;d->end_point=(lie_cuda_completion_ticket){0};d->phase=LIE_QDEC_START;p->decode_active=1;return LIE_OK;
}
static lie_status append(lie_cuda_qwen_serial_decode *d,lie_error *e) {
    if(d->round_kept>d->token_capacity-d->token_count)return fail(e,LIE_BACKEND_FAILED,"Original decode output exceeded admitted metadata");
    memcpy(d->tokens+d->token_count,d->round_tokens,(size_t)d->round_kept*4);d->token_count+=d->round_kept;return LIE_OK;
}
static lie_status round_commit(lie_cuda_qwen_serial_decode *d,lie_error *e) {
    lie_cuda_qwen_serial_sample *s=d->main;
    uint32_t remaining=d->request.count-d->token_count;
    if(!s->rows || s->rows>16 || !s->kept || s->kept>s->rows || s->emitted!=(s->kept<remaining?s->kept:remaining) ||
       d->rounds>=d->options.maximum_tokens-1 || (!d->options.mtp && (s->rows!=1 || s->kept!=1)) ||
       s->rows-1>UINT64_MAX-d->drafted || s->kept-1>UINT64_MAX-d->accepted)
        return fail(e,LIE_BACKEND_FAILED,"Original completed decode round has invalid width/keep/capture counts");
    d->round_kept=s->kept;d->round_emitted=s->emitted;memcpy(d->round_tokens,s->picks,(size_t)s->kept*4);
    d->keeps[d->rounds]=s->kept;d->widths[d->rounds]=s->rows;++d->rounds;
    if(d->options.mtp) {d->drafted+=s->rows-1;d->accepted+=s->kept-1;d->unabsorbed=1;}
    else TRY(append(d,e)); /* Original serial appends BEFORE grammar.advance. */
    d->phase=LIE_QDEC_ADVANCE;return LIE_OK;
}
static lie_status finish_result(lie_cuda_qwen_serial_decode *d,lie_error *e) {
    uint32_t pos=d->owner->compute.positions[0];
    if(pos<d->position0 || pos-d->position0!=d->token_count-1)
        return fail(e,LIE_BACKEND_FAILED,"Original decode committed State position differs from the complete kept prefix");
    d->committed_count=pos-d->position0;d->phase=LIE_QDEC_DONE;d->owner->decode_active=0;return LIE_OK;
}
static lie_status draft_take(lie_cuda_qwen_serial_decode *d,uint32_t final,lie_error *e) {
    lie_cuda_qwen_serial_draft_result value;
    TRY(lie_cuda_qwen_serial_draft_result_get(d->draft,&value,e));d->draft_loan=1;
    if(value.count>15 || (final && value.count))return fail(e,LIE_BACKEND_FAILED,"Original decode draft count differs from admitted chain");
    d->proposal_count=value.count;if(value.count)memcpy(d->proposals,value.tokens,(size_t)value.count*4);
    d->source_owned=value.source_pending;
    TRY(lie_cuda_qwen_serial_draft_release(d->draft,e));d->draft_loan=d->draft_owned=0;
    TRY(lie_cuda_qwen_serial_sample_release(d->main,e));d->unabsorbed=0;
    if(final) {TRY(lie_qser_decode_final_ordered(d->owner,e));return finish_result(d,e);}
    d->phase=LIE_QDEC_LOOP;return LIE_OK;
}
static lie_status end_prepare(lie_cuda_qwen_serial_decode *d,lie_error *e) {
    uint32_t ready=0;TRY(lie_cuda_qwen_serial_finish(d->owner,(lie_cuda_completion_ticket){0},&ready,e));
    if(!ready) {
        d->end_queued=1;lie_cuda_completion_ticket point={0};
        lie_status r=lie_cuda_completion_arm(d->owner->compute.completion,&point,e);
        d->end_point=point;if(point.owner)d->end_owned=1;if(r!=LIE_OK)return r;
    }
    d->phase=LIE_QDEC_END_SYNC;return LIE_OK;
}
static lie_status end_retire(lie_cuda_qwen_serial_decode *d,lie_error *e) {
    if(d->end_owned) {
        uint32_t ready=0;TRY(lie_cuda_completion_observe(d->owner->compute.completion,d->end_point,&ready,e));
        if(!ready)return fail(e,LIE_BACKEND_FAILED,"Original synchronized decode end frontier is not complete");
        TRY(lie_cuda_completion_retire(d->owner->compute.completion,d->end_point,e));d->end_owned=0;
    }
    if(d->end_queued) {
        uint32_t ready=0;TRY(lie_cuda_qwen_serial_finish(d->owner,d->end_point,&ready,e));
        if(!ready)return fail(e,LIE_BACKEND_FAILED,"Original synchronized decode end retains final commit/guard");
        d->end_queued=0;
    }
    if(d->draft && d->draft->source_pending) {
        uint32_t ready=0;TRY(lie_cuda_qwen_serial_draft_source_retire(d->draft,d->end_point,&ready,e));
        if(!ready)return fail(e,LIE_BACKEND_FAILED,"Original synchronized decode end retains unused absorb source");
        d->source_owned=0;
    }
    if(d->options.mtp && d->unabsorbed) {d->phase=LIE_QDEC_FINAL_BEGIN;return LIE_OK;}
    if(d->main->phase==LIE_QSS_DONE)TRY(lie_cuda_qwen_serial_sample_release(d->main,e));
    return finish_result(d,e);
}
static lie_status progress(lie_cuda_qwen_serial_decode *d,lie_error *e) {
    lie_cuda_qwen_serial *p=d->owner;lie_cuda_qwen_serial_sample *s=d->main;
    if(d->phase==LIE_QDEC_START) {
        /* Original torch.cuda.synchronize then perf_counter, not an extra
         * intermediate HOST synchronization, event, queue or worker. */
        TRY(cuda_result(cudaDeviceSynchronize(),e));TRY(now(&d->start_ns,e));
        if(d->options.mtp)d->phase=LIE_QDEC_DRAFT_BEGIN;
        else {TRY(lie_cuda_qwen_serial_sample_release(s,e));d->phase=LIE_QDEC_LOOP;}return LIE_OK;
    }
    if(d->phase==LIE_QDEC_DRAFT_BEGIN || d->phase==LIE_QDEC_FINAL_BEGIN) {
        uint32_t n=d->phase==LIE_QDEC_FINAL_BEGIN?0:d->request.count-d->token_count;
        if(n>d->options.depth)n=d->options.depth;
        d->draft_owned=1;TRY(lie_cuda_qwen_serial_draft_begin(d->draft,n,e));
        d->phase=d->phase==LIE_QDEC_FINAL_BEGIN?LIE_QDEC_FINAL:LIE_QDEC_DRAFT;return LIE_OK;
    }
    if(d->phase==LIE_QDEC_DRAFT || d->phase==LIE_QDEC_FINAL) {
        if(d->draft->phase!=LIE_QSD_DONE)return lie_cuda_qwen_serial_draft_step(d->draft,e);
        return draft_take(d,d->phase==LIE_QDEC_FINAL,e);
    }
    if(d->phase==LIE_QDEC_LOOP) {d->phase=stopped(d)?LIE_QDEC_END_PREPARE:LIE_QDEC_MAIN_BEGIN;return LIE_OK;}
    if(d->phase==LIE_QDEC_MAIN_BEGIN) {
        int32_t tokens[16];tokens[0]=d->tokens[d->token_count-1];
        if(d->proposal_count)memcpy(tokens+1,d->proposals,(size_t)d->proposal_count*4);
        lie_cuda_qwen_serial_sample_window w={1,sizeof(w),d->proposal_count+1,d->request.count-d->token_count,
            d->request.stop_eos,d->options.mtp,tokens};
        d->main_owned=1;TRY(lie_cuda_qwen_serial_sample_begin(s,&w,e));d->phase=LIE_QDEC_MAIN;return LIE_OK;
    }
    if(d->phase==LIE_QDEC_MAIN) {
        if(s->phase==LIE_QSS_ADVANCE)return round_commit(d,e);
        return lie_cuda_qwen_serial_sample_step(s,e);
    }
    if(d->phase==LIE_QDEC_ADVANCE) {
        TRY(lie_cuda_qwen_serial_sample_step(s,e));
        if(s->phase!=LIE_QSS_DONE)return fail(e,LIE_BACKEND_FAILED,"Original decode grammar advance did not finish its main consumer");
        if(d->options.mtp)TRY(append(d,e)); /* Original MTP advances ALL before out.extend. */
        if(d->draft && d->draft->source_pending) {
            uint32_t ready=0;TRY(lie_cuda_qwen_serial_draft_source_retire(d->draft,s->point,&ready,e));
            if(!ready)return fail(e,LIE_BACKEND_FAILED,"Original current sampler did not cover the earlier unused absorb");
            d->source_owned=0;
        }
        d->main_owned=0;d->phase=LIE_QDEC_EMIT;return LIE_OK;
    }
    if(d->phase==LIE_QDEC_EMIT) {
        if(d->request.on_tokens && d->round_emitted) {
            uint32_t stop=0;d->callback_active=1;p->decode_enter=0;
            lie_status r=d->request.on_tokens(d->request.userdata,d->round_tokens,d->round_emitted,&stop,e);
            p->decode_enter=1;d->callback_active=0;if(r!=LIE_OK)return r;
            if(stop>1)return fail(e,LIE_INVALID,"Original decode callback stop must be zero or one");
            d->callback_stopped=stop;
        }
        if(d->callback_stopped || stopped(d))d->phase=LIE_QDEC_END_PREPARE;
        else if(d->options.mtp)d->phase=LIE_QDEC_DRAFT_BEGIN;
        else {TRY(lie_cuda_qwen_serial_sample_release(s,e));d->phase=LIE_QDEC_LOOP;}return LIE_OK;
    }
    if(d->phase==LIE_QDEC_END_PREPARE)return end_prepare(d,e);
    if(d->phase==LIE_QDEC_END_SYNC) {
        TRY(cuda_result(cudaDeviceSynchronize(),e));TRY(now(&d->end_ns,e));
        if(d->end_ns<d->start_ns)return fail(e,LIE_BACKEND_FAILED,"Original serial decode monotonic clock moved backwards");
        d->phase=LIE_QDEC_END_RETIRE;return LIE_OK;
    }
    if(d->phase==LIE_QDEC_END_RETIRE)return end_retire(d,e);
    return LIE_OK;
}
lie_status lie_cuda_qwen_serial_decode_step(lie_cuda_qwen_serial_decode *d,lie_error *e) {
    TRY(checked(d,0,e));d->owner->decode_enter=1;lie_status r=progress(d,e);d->owner->decode_enter=0;return r==LIE_OK?r:poison(d,r);
}
lie_status lie_cuda_qwen_serial_decode_result_get(lie_cuda_qwen_serial_decode *d,lie_cuda_qwen_serial_decode_result *out,lie_error *e) {
    TRY(checked(d,0,e));
    if(d->phase!=LIE_QDEC_DONE || d->borrowed || !lie_qser_destination(d->owner,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_decode_result)))
        return fail(e,LIE_INVALID,"Original serial decode result is unfinished, borrowed or aliased");
    uint32_t count=d->token_count<d->request.count?d->token_count:d->request.count;
    double seconds=(double)(d->end_ns-d->start_ns)*1e-9;
    *out=(lie_cuda_qwen_serial_decode_result){.token_count=count,.committed_count=d->committed_count,
        .rounds=d->rounds,.internal_token_count=d->token_count,.source_pending=d->draft?d->draft->source_pending:0,
        .callback_stopped=d->callback_stopped,.tokens=d->tokens,.committed=d->tokens,.keeps=d->options.mtp?d->keeps:NULL,.widths=d->widths,
        .drafted=d->drafted,.accepted=d->accepted,.seconds=seconds,.tokens_per_second=seconds?(count-1)/seconds:0};d->borrowed=1;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_decode_release(lie_cuda_qwen_serial_decode *d,lie_error *e) {
    TRY(checked(d,1,e));
    if(d->phase!=LIE_QDEC_DONE && !(d->phase==LIE_QDEC_FAILED && d->borrowed))return fail(e,LIE_INVALID,"Original serial decode result is not releasable");
    d->borrowed=0;if(d->phase==LIE_QDEC_DONE)d->phase=LIE_QDEC_IDLE;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_decode_snapshot(lie_cuda_qwen_serial_decode *d,lie_cuda_qwen_serial_decode_status *out,lie_error *e) {
    TRY(checked(d,1,e));lie_cuda_qwen_serial *p=d->owner;
    if(!lie_qser_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_decode_status)))return fail(e,LIE_INVALID,"Invalid original serial decode status destination");
    lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(p->compute.completion,&cs,e));
    *out=(lie_cuda_qwen_serial_decode_status){.phase=p->phase==LIE_QSER_FAILED?LIE_QDEC_FAILED:d->phase,.count=d->request.count,
        .internal_token_count=d->token_count,.rounds=d->rounds,.borrowed=d->borrowed,
        .poll_required=p->phase==LIE_QSER_STAGE || p->mtp_phase==LIE_QSER_MTP_STAGE,
        .io_pending=p->compute.batch[0].io_active+p->compute.batch[1].io_active,
        .completion_pending=cs.phase==LIE_CUDA_COMPLETION_ARMED,.source_pending=d->draft?d->draft->source_pending:0,
        .callback_active=d->callback_active,.closing=d->closing,.drafted=d->drafted,.accepted=d->accepted,.metadata_bytes=d->own.metadata};return LIE_OK;
}
int lie_cuda_qwen_serial_decode_fd(const lie_cuda_qwen_serial_decode *d,uint32_t io,uint32_t kind) {
    return d?lie_cuda_qwen_serial_fd(d->owner,io,kind):-1;
}
static lie_status foreign(lie_cuda_qwen_serial_decode *d,lie_error *e) {
    lie_cuda_qwen_serial *p=d->owner;
    if(p->cache_active || p->prefill_active || p->warm_active || (p->output_borrowed && !d->main_owned) ||
       (p->sample_active && !d->main_owned) || (p->draft_active && !d->draft_owned) ||
       (p->mtp_phase!=LIE_QSER_MTP_IDLE && !d->draft_owned) ||
       (p->draft && p->draft->source_pending && ((!d->source_owned && !d->draft_owned) || p->draft!=d->draft)) ||
       (family(p)->active && family(p)->active!=p->resources))
        return fail(e,LIE_INVALID,"Original decode teardown refuses a foreign producer/consumer/source");
    return LIE_OK;
}
static lie_status abort_owned(lie_cuda_qwen_serial_decode *d,lie_error *e) {
    lie_cuda_qwen_serial *p=d->owner;TRY(foreign(d,e));
    if(d->end_owned) {
        lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(p->compute.completion,&cs,e));
        if(cs.phase!=LIE_CUDA_COMPLETION_FAILED) {
            if(d->end_point.owner!=p->compute.completion || d->end_point.generation!=cs.generation)
                return fail(e,LIE_INVALID,"Original decode teardown refuses a foreign end frontier");
            TRY(cuda_result(cudaStreamSynchronize(p->compute.stream),e));uint32_t ready=0;
            TRY(lie_cuda_completion_observe(p->compute.completion,d->end_point,&ready,e));
            if(!ready)return fail(e,LIE_BACKEND_FAILED,"Drained original decode endpoint is not ready");
            TRY(lie_cuda_completion_retire(p->compute.completion,d->end_point,e));
        }
        d->end_owned=0;
    }
    if(d->main_owned) {TRY(lie_cuda_qwen_serial_sample_abort(d->main,e));d->main_owned=0;}
    if(d->draft_owned || d->source_owned) {
        TRY(lie_cuda_qwen_serial_draft_abort(d->draft,e));
        if(d->draft_loan) {TRY(lie_cuda_qwen_serial_draft_release(d->draft,e));d->draft_loan=0;}
        d->draft_owned=d->source_owned=0;
    }
    TRY(lie_cuda_qwen_serial_abort(p,e));d->aborted=1;d->phase=LIE_QDEC_FAILED;p->decode_active=0;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_decode_abort(lie_cuda_qwen_serial_decode *d,lie_error *e) {
    TRY(checked(d,1,e));d->owner->decode_enter=1;lie_status r=abort_owned(d,e);d->owner->decode_enter=0;return r;
}
lie_status lie_cuda_qwen_serial_decode_close(lie_cuda_qwen_serial_decode **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing original serial decode handle");
    lie_cuda_qwen_serial_decode *d=*out;
    if(!d)return LIE_OK;
    TRY(checked(d,1,e));lie_cuda_qwen_serial *p=d->owner;TRY(foreign(d,e));
    if(!lie_qser_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_decode *)) || d->borrowed ||
       (d->phase!=LIE_QDEC_IDLE && d->phase!=LIE_QDEC_DONE && d->phase!=LIE_QDEC_FAILED))
        return fail(e,LIE_INVALID,"Original decode close retains an active request or HOST result loan");
    if((d->phase==LIE_QDEC_FAILED || p->phase==LIE_QSER_FAILED) && !d->aborted)TRY(lie_cuda_qwen_serial_decode_abort(d,e));
    /* Normal final unused absorb remains owned by the retained draft/model,
     * not this metadata. No extra hot or post-timer synchronization here. */
    d->closing=1;
    if(d->held) {--d->main->decode_holds;if(d->draft)--d->draft->decode_holds;d->held=0;}
    lie_qser_unreserve(p,&d->own);p->decode=NULL;p->decode_active=0;free(d);*out=NULL;return LIE_OK;
}
