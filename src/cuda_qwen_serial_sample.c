/* SPDX-License-Identifier: MIT */
/* Original Engine.sample, prefill first token and serial_decode/mtp_decode
 * main consumers. Numerical implementations retain separate provenance. */
#include "cuda_qwen_serial_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static int overlap(const void *a,uint64_t n,const void *b,uint64_t m) {if(!a || !b || !n || !m)return 0;uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return x<=y?y-x<n:x-y<m;}
static lie_cuda_qwen_serial_resources *family(lie_cuda_qwen_serial *p) {return p->parent?p->parent->resources:p->resources;}
static lie_status checked(lie_cuda_qwen_serial_sample *s,uint32_t failed,lie_error *e) {
    if(!s || !s->owner)return fail(e,LIE_INVALID,"Missing original serial sampling owner");
    lie_cuda_qwen_serial *p=s->owner;
    TRY(lie_qser_owner(p,1,e));
    if(p->sample!=s || p->sample_enter || p->cache_enter || p->prefill_enter)return fail(e,LIE_INVALID,"Original serial sampling owner is detached or reentered");
    /* Admission/status may inspect this State's producer. Actual operations
     * below validate its exact READY owner before taking any output loan. */
    p->sample_enter=1;p->cache_enter=p->cache_active;p->prefill_enter=p->prefill_active;
    lie_status r=lie_qser_owner(p,failed,e);p->sample_enter=p->cache_enter=p->prefill_enter=0;if(r!=LIE_OK)return r;
    if(!failed && (s->phase==LIE_QSS_FAILED || s->closing))return fail(e,LIE_BACKEND_FAILED,"Original serial sampling owner is poisoned or closing");
    return LIE_OK;
}
static lie_status poison(lie_cuda_qwen_serial_sample *s,lie_status r) {s->phase=LIE_QSS_FAILED;return lie_qser_poison(s->owner,r);}
static lie_status reserve(lie_cuda_qwen_serial *p,lie_qss_reservation z,lie_error *e) {
    lie_cuda_qwen_serial_resources *b=family(p);
    if(z.device>b->layout.options.device_budget_bytes-b->reserved_device || z.pinned>b->layout.options.pinned_budget_bytes-b->reserved_pinned ||
       z.metadata>b->layout.options.metadata_budget_bytes-b->reserved_metadata || z.device>UINT64_MAX-p->sizes.device_bytes ||
       z.pinned>UINT64_MAX-p->sizes.pinned_bytes || z.metadata>UINT64_MAX-p->sizes.metadata_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Original serial sampling exceeds the remaining family reservation");
    b->reserved_device+=z.device;b->reserved_pinned+=z.pinned;b->reserved_metadata+=z.metadata;
    p->sizes.device_bytes+=z.device;p->sizes.pinned_bytes+=z.pinned;p->sizes.metadata_bytes+=z.metadata;return LIE_OK;
}
static void unreserve(lie_cuda_qwen_serial *p,lie_qss_reservation *z) {
    lie_cuda_qwen_serial_resources *b=family(p);
    b->reserved_device-=z->device;b->reserved_pinned-=z->pinned;b->reserved_metadata-=z->metadata;
    p->sizes.device_bytes-=z->device;p->sizes.pinned_bytes-=z->pinned;p->sizes.metadata_bytes-=z->metadata;*z=(lie_qss_reservation){0};
}
static lie_status reserve_profile(lie_cuda_qwen_serial *p,lie_qss_reservation *z,lie_error *e) {
    lie_cuda_qwen_serial_resources *b=family(p);
    lie_qss_reservation next={b->layout.options.device_budget_bytes-b->reserved_device,
        b->layout.options.pinned_budget_bytes-b->reserved_pinned,b->layout.options.metadata_budget_bytes-b->reserved_metadata};
    TRY(reserve(p,next,e));*z=next;return LIE_OK;
}
static lie_status shrink(lie_cuda_qwen_serial *p,lie_qss_reservation *z,lie_qss_reservation exact,lie_error *e) {
    if(exact.device>z->device || exact.pinned>z->pinned || exact.metadata>z->metadata)
        return fail(e,LIE_BACKEND_FAILED,"Original serial consumer exceeded its startup reservation");
    lie_qss_reservation delta={z->device-exact.device,z->pinned-exact.pinned,z->metadata-exact.metadata};
    unreserve(p,&delta);*z=exact;return LIE_OK;
}
static lie_status profiles(lie_cuda_qwen_serial_sample *s,lie_error *e) {
    lie_cuda_qwen_serial *p=s->owner;uint32_t v=p->compute.c->vocab;
    if(s->options.grammar) {
        lie_cuda_grammar_mask_options o={1,sizeof(o),v,s->maximum_rows,v,
            family(p)->layout.options.device_budget_bytes-family(p)->reserved_device,
            family(p)->layout.options.pinned_budget_bytes-family(p)->reserved_pinned,
            (size_t)(family(p)->layout.options.metadata_budget_bytes-family(p)->reserved_metadata)};
        lie_cuda_grammar_mask_sizes z;TRY(lie_cuda_grammar_mask_plan(&o,&z,e));
        lie_qss_reservation held={z.device_bytes,z.pinned_bytes,z.metadata_bytes};TRY(reserve(p,held,e));s->mask_sizes=held;
        TRY(lie_cuda_grammar_mask_create(p->compute.memory,p->compute.completion,&o,&s->mask,e));
    }
    /* SDK query results determine exact private sizes. Reserve the entire
     * remaining ceiling BEFORE each synchronous startup constructor, shrink
     * only after success. A partial failure retains its ceiling until close;
     * no other owner can spend it or mistake it for actual allocated bytes. */
    TRY(reserve_profile(p,&s->sampling,e));
    lie_cuda_sampling_streams_options o={1,sizeof(o),1,s->maximum_rows,s->maximum_rows,v,&s->options.sampling,
        s->sampling.device,s->sampling.pinned,s->sampling.metadata};
    TRY(lie_cuda_sampling_streams_create(p->compute.memory,p->compute.completion,&o,&s->sampler,e));
    lie_cuda_sampling_streams_sizes z;TRY(lie_cuda_sampling_streams_sizes_get(s->sampler,&z,e));
    TRY(shrink(p,&s->sampling,(lie_qss_reservation){z.device_bytes,z.pinned_bytes,z.metadata_bytes},e));
    if(s->options.probabilities) {
        lie_probabilities_status ps;TRY(lie_probabilities_snapshot(s->options.probabilities,&ps,e));
        TRY(reserve_profile(p,&s->capture_sizes,e));
        lie_cuda_logprob_capture_options c={1,sizeof(c),v,ps.top,s->maximum_rows,s->maximum_rows,
            s->capture_sizes.device,s->capture_sizes.pinned,s->capture_sizes.metadata};
        TRY(lie_cuda_logprob_capture_create(p->compute.memory,p->compute.completion,&c,s->options.logprob_lse,&s->capture,e));
        lie_cuda_logprob_capture_sizes cz;TRY(lie_cuda_logprob_capture_sizes_get(s->capture,&cz,e));
        TRY(shrink(p,&s->capture_sizes,(lie_qss_reservation){cz.device_bytes,cz.pinned_bytes,cz.metadata_bytes},e));
    }
    return LIE_OK;
}
lie_status lie_qser_reserve(lie_cuda_qwen_serial *p,lie_qss_reservation z,lie_error *e) {return reserve(p,z,e);}
void lie_qser_unreserve(lie_cuda_qwen_serial *p,lie_qss_reservation *z) {unreserve(p,z);}
lie_status lie_qser_reserve_profile(lie_cuda_qwen_serial *p,lie_qss_reservation *z,lie_error *e) {return reserve_profile(p,z,e);}
lie_status lie_qser_shrink(lie_cuda_qwen_serial *p,lie_qss_reservation *z,lie_qss_reservation exact,lie_error *e) {return shrink(p,z,exact,e);}
lie_status lie_cuda_qwen_serial_sample_create(lie_cuda_qwen_serial *p,const lie_cuda_qwen_serial_sample_options *o,
    lie_cuda_qwen_serial_sample **out,lie_error *e) {
    TRY(lie_qser_owner(p,0,e));
    if(p->sample || p->prefill || p->output_borrowed || p->mtp_phase!=LIE_QSER_MTP_IDLE || p->warm_active || p->finish_queued ||
       (p->phase!=LIE_QSER_IDLE && p->phase!=LIE_QSER_COMMITTED) ||
       !lie_qser_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_sample *)) || *out ||
       !lie_qser_destination(p,o,sizeof(*o),_Alignof(lie_cuda_qwen_serial_sample_options)) || overlap(out,sizeof(*out),o,sizeof(*o)) ||
       o->abi_version!=1 || o->struct_bytes!=sizeof(*o) || (o->grammar && o->probabilities) ||
       (!!o->probabilities!=!!o->logprob_lse))return fail(e,LIE_INVALID,"Invalid original serial sampling construction or reply consumers");
    if(family(p)->active && family(p)->active!=p->resources)return fail(e,LIE_INVALID,"Original serial sampling construction refuses another State's active scratch");
    lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(p->compute.completion,&cs,e));
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original serial sampling construction requires retired completion");
    uint32_t rows=p->options.resources.depth+1;
    if(o->grammar) {
        lie_grammar_constraint_status g;TRY(lie_grammar_constraint_snapshot(o->grammar,&g,e));
        if(g.failed || g.vocabulary!=p->compute.c->vocab || g.maximum_rows<rows || g.windows || g.advanced_tokens || g.holds)
            return fail(e,LIE_INVALID,"Original serial grammar must be a fresh exclusive model reply");
    }
    if(o->probabilities) {uint32_t v;TRY(lie_probabilities_vocabulary(o->probabilities,&v,e));
        if(v!=p->compute.c->vocab)return fail(e,LIE_INVALID,"Original serial probabilities differ from the model vocabulary");}
    lie_qss_reservation own={0,0,sizeof(lie_cuda_qwen_serial_sample)+(uint64_t)rows*20};
    TRY(reserve(p,own,e));lie_cuda_qwen_serial_sample *s=calloc(1,(size_t)own.metadata);
    if(!s) {unreserve(p,&own);return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original serial consumer metadata");}
    s->owner=p;s->options=*o;s->own=own;s->maximum_rows=rows;s->phase=LIE_QSS_FAILED;
    /* uint64 positions precede all I32 arrays for natural alignment. */
    s->positions=(uint64_t *)(s+1);s->input=(int32_t *)(s->positions+rows);s->parents=s->input+rows;s->picks=s->parents+rows;
    p->sample=s;*out=s;lie_status r=LIE_OK;
    if(o->grammar) {r=lie_grammar_constraint_hold(o->grammar,e);if(r==LIE_OK)s->grammar_held=1;}
    if(r==LIE_OK && o->probabilities) {r=lie_probabilities_hold(o->probabilities,e);if(r==LIE_OK)s->probabilities_held=1;}
    if(r==LIE_OK)r=profiles(s,e);
    if(r!=LIE_OK)return poison(s,r);
    s->phase=LIE_QSS_IDLE;
    return LIE_OK;
}
static lie_status mask_begin(lie_cuda_qwen_serial_sample *s,lie_error *e) {
    if(!s->options.grammar) {s->phase=LIE_QSS_SAMPLE;return LIE_OK;}
    if(s->first || !s->speculative) {
        /* Constraint.mask(None): root is already accepted and never advanced
         * by _window. This prepares its one current bitmask AFTER forward. */
        const int32_t root=0,parent=-1;TRY(lie_grammar_constraint_prepare(s->options.grammar,&root,&parent,1,&s->grammar_window,e));
    } else TRY(lie_grammar_constraint_window_validate(s->options.grammar,&s->grammar_window,e));
    s->mask_pending=1;s->phase=LIE_QSS_MASK;
    return lie_cuda_grammar_mask_begin(s->mask,s->logits,s->owner->compute.c->vocab,0,&s->grammar_window,s->guard,e);
}
lie_status lie_cuda_qwen_serial_sample_first(lie_cuda_qwen_serial_sample *s,lie_cuda_qwen_serial_cache *cache,
    lie_cuda_qwen_serial_prefill *prefill,lie_error *e) {
    TRY(checked(s,0,e));lie_cuda_qwen_serial *p=s->owner;
    if(s->phase!=LIE_QSS_IDLE || s->borrowed || (!!cache==!!prefill) || p->warm_active || p->mtp_phase!=LIE_QSER_MTP_IDLE || p->finish_queued ||
       (cache && (p->cache!=cache || cache->phase!=LIE_QSCACHE_READY || !cache->prefill)) ||
       (prefill && (p->cache_active || p->prefill!=prefill || prefill->phase!=LIE_QPREF_READY)))
        return fail(e,LIE_INVALID,"Original first-token sampling requires the exact ready cache or prefill owner");
    lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(p->compute.completion,&cs,e));
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original first-token sampler requires retired completion");
    if(s->first_tokens==UINT64_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original first-token counter exhausted");
    s->cache=cache;s->prefill=cache?cache->prefill:prefill;s->first=1;s->rows=s->remaining=1;s->speculative=s->stop_eos=0;
    s->frontier_generation=cs.generation;s->frontier_completed=cs.completed;p->sample_active=1;p->sample_enter=1;
    lie_cuda_qwen_serial_prefill_output value;lie_status r=cache?lie_cuda_qwen_serial_cache_output_get(cache,&value,e):lie_cuda_qwen_serial_prefill_output_get(prefill,&value,e);
    if(r==LIE_OK) {s->logits=value.logits;s->guard=value.guard;s->positions[0]=value.position;r=mask_begin(s,e);}
    p->sample_enter=0;return r==LIE_OK?r:poison(s,r);
}
static lie_status begin(lie_cuda_qwen_serial_sample *s,const lie_cuda_qwen_serial_sample_window *w,lie_error *e) {
    lie_cuda_qwen_serial *p=s->owner;s->first=0;s->rows=w->rows;s->remaining=w->remaining;s->stop_eos=w->stop_eos;s->speculative=w->speculative;
    memcpy(s->input,w->tokens,(size_t)w->rows*4);for(uint32_t i=0;i<w->rows;++i)s->parents[i]=(int32_t)i-1;
    if(w->speculative && s->options.grammar) {
        TRY(lie_grammar_constraint_prepare(s->options.grammar,s->input,s->parents,s->rows,&s->grammar_window,e));
        if(!s->grammar_window.rows || s->grammar_window.rows>s->rows)return fail(e,LIE_BACKEND_FAILED,"Original grammar lost the serial pending root");
        s->rows=s->grammar_window.rows;memcpy(s->input,s->grammar_window.tokens,(size_t)s->rows*4);
    }
    for(uint32_t i=0;i<s->rows;++i)s->positions[i]=(uint64_t)p->compute.positions[0]+1+i;
    lie_cuda_qwen_serial_window q={1,sizeof(q),0,1,s->rows,0,s->input,NULL};uint32_t accepted=0;lie_cuda_qwen_serial_ticket t;
    TRY(lie_cuda_qwen_serial_begin(p,&q,&t,&accepted,e));
    if(!accepted)return fail(e,LIE_BACKEND_FAILED,"Admitted original serial round did not retain its forward");
    s->main_ticket=t;s->phase=LIE_QSS_FORWARD;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_sample_begin(lie_cuda_qwen_serial_sample *s,const lie_cuda_qwen_serial_sample_window *w,lie_error *e) {
    TRY(checked(s,0,e));lie_cuda_qwen_serial *p=s->owner;
    if(s->phase!=LIE_QSS_IDLE || s->borrowed || (s->decode_holds && !p->decode_enter) || p->prefill_active || p->cache_active || p->output_borrowed ||
       p->warm_active || p->mtp_phase!=LIE_QSER_MTP_IDLE || p->finish_queued || (p->phase!=LIE_QSER_IDLE && p->phase!=LIE_QSER_COMMITTED) ||
       !lie_qser_destination(p,w,sizeof(*w),_Alignof(lie_cuda_qwen_serial_sample_window)) || w->abi_version!=1 || w->struct_bytes!=sizeof(*w) ||
       !w->rows || w->rows>s->maximum_rows || !w->remaining || w->stop_eos>1 || w->speculative>1 || (!w->speculative && w->rows!=1) ||
       !lie_qser_destination(p,w->tokens,(size_t)w->rows*4,_Alignof(int32_t)) ||
       w->rows>p->options.resources.capacity-p->compute.positions[0])
        return fail(e,LIE_INVALID,"Invalid original serial round metadata or retained producer");
    for(uint32_t i=0;i<w->rows;++i)if(w->tokens[i]<0 || (uint32_t)w->tokens[i]>=p->compute.c->vocab)
        return fail(e,LIE_INVALID,"Original serial round token is outside the model vocabulary");
    if(family(p)->active && family(p)->active!=p->resources)return fail(e,LIE_INVALID,"Original serial round refuses another State's active scratch");
    if(s->rounds==UINT64_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Original serial round counter exhausted");
    lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(p->compute.completion,&cs,e));
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_INVALID,"Original serial round requires retired completion");
    s->frontier_generation=cs.generation;s->frontier_completed=cs.completed;p->sample_active=1;p->sample_enter=1;
    lie_status r=begin(s,w,e);p->sample_enter=0;return r==LIE_OK?r:poison(s,r);
}
static lie_status latest(lie_cuda_qwen_serial_sample *s,lie_error *e) {
    lie_cuda_completion_state cs;TRY(lie_cuda_completion_snapshot(s->owner->compute.completion,&cs,e));
    if(cs.phase!=LIE_CUDA_COMPLETION_IDLE)return fail(e,LIE_BACKEND_FAILED,"Original serial consumer did not retire its completion");
    s->point=(lie_cuda_completion_ticket){s->owner->compute.completion,cs.generation};uint32_t done=0;
    TRY(lie_qser_completed(s->owner,s->point,s->frontier_generation,s->frontier_completed,&done,e));
    if(!done)return fail(e,LIE_BACKEND_FAILED,"Original serial consumer has no checked later completion");
    return LIE_OK;
}
static uint32_t eos(const lie_cuda_qwen_serial_sample *s,int32_t tok) {
    for(uint32_t i=0;i<s->owner->compute.c->eos_count;++i)if((uint32_t)tok==s->owner->compute.c->eos[i])return 1;
    return 0;
}
static lie_status sampled(lie_cuda_qwen_serial_sample *s,lie_error *e) {
    TRY(lie_cuda_sampling_streams_take(s->sampler,s->sample_ticket,s->picks,s->rows,e));
    if(s->mask_pending) {TRY(lie_cuda_grammar_mask_take(s->mask,e));s->mask_pending=0;}
    TRY(latest(s,e));uint32_t status;memcpy(&status,s->owner->compute.pinned.data,4);
    if(status)return fail(e,LIE_BACKEND_FAILED,"Original serial producing model guard rejected its completed logits");
    s->kept=1;
    for(uint32_t i=1;i<s->rows;++i) {
        if(s->picks[i-1]!=s->input[i] || (s->stop_eos && eos(s,s->picks[i-1])))break;
        ++s->kept;
    }
    s->emitted=s->kept<s->remaining?s->kept:s->remaining;s->phase=s->capture?LIE_QSS_CAPTURE_BEGIN:(s->first?LIE_QSS_ADVANCE:LIE_QSS_COMMIT);return LIE_OK;
}
static lie_status progress(lie_cuda_qwen_serial_sample *s,lie_error *e) {
    lie_cuda_qwen_serial *p=s->owner;
    if(s->phase==LIE_QSS_FORWARD) {
        if(p->phase!=LIE_QSER_OUTPUT)return lie_cuda_qwen_serial_step(p,e);
        lie_cuda_qwen_serial_output value;TRY(lie_cuda_qwen_serial_output_get(p,s->main_ticket,&value,e));
        if(value.rows!=s->rows || value.logit_rows!=s->rows || value.vocabulary!=p->compute.c->vocab || value.prefill)
            return fail(e,LIE_BACKEND_FAILED,"Original serial forward differs from its admitted sampling rows");
        s->logits=value.logits;s->guard=value.guard;return mask_begin(s,e);
    }
    if(s->phase==LIE_QSS_MASK) {uint32_t submitted=0;TRY(lie_cuda_grammar_mask_observe(s->mask,&submitted,e));if(submitted)s->phase=LIE_QSS_SAMPLE;return LIE_OK;}
    if(s->phase==LIE_QSS_SAMPLE) {
        if(!s->sample_ticket.owner) {
            const int32_t starts[2]={0,(int32_t)s->rows};const uint32_t slot=0;
            lie_cuda_sampling_streams_args a={1,sizeof(a),1,s->rows,1,s->logits,s->guard,starts,&slot,s->positions};
            return lie_cuda_sampling_streams_begin(s->sampler,&a,&s->sample_ticket,e);
        }
        uint32_t ready=0;TRY(lie_cuda_sampling_streams_observe(s->sampler,s->sample_ticket,&ready,e));if(!ready)return LIE_OK;return sampled(s,e);
    }
    if(s->phase==LIE_QSS_CAPTURE_BEGIN) {
        /* Original capture(logits[:n], sampled[:n], positions[:n]): contiguous
         * view, no index_select, even for a shortened accepted prefix. */
        lie_cuda_span prefix={s->logits.data,(uint64_t)s->emitted*p->compute.c->vocab*2};
        TRY(lie_cuda_logprob_capture_binding(s->capture,p->compute.memory,p->compute.completion,p->compute.c->vocab,s->emitted,s->emitted,s->options.probabilities,e));
        s->phase=LIE_QSS_CAPTURE;
        return lie_cuda_logprob_capture_begin(s->capture,prefix,s->emitted,s->picks,s->positions,NULL,s->emitted,s->guard,s->options.probabilities,e);
    }
    if(s->phase==LIE_QSS_CAPTURE) {uint32_t ready=0;TRY(lie_cuda_logprob_capture_observe(s->capture,&ready,e));if(!ready)return LIE_OK;
        TRY(lie_cuda_logprob_capture_take(s->capture,e));TRY(latest(s,e));s->phase=s->first?LIE_QSS_ADVANCE:LIE_QSS_COMMIT;return LIE_OK;}
    if(s->phase==LIE_QSS_COMMIT) {
        uint32_t ready=0;TRY(lie_cuda_qwen_serial_output_retire(p,s->main_ticket,s->point,&ready,e));if(!ready)return LIE_OK;
        TRY(lie_cuda_qwen_serial_commit(p,s->main_ticket,s->kept,e));s->phase=LIE_QSS_ADVANCE;return LIE_OK;
    }
    if(s->phase==LIE_QSS_ADVANCE) {
        if(s->options.grammar)TRY(lie_grammar_constraint_advance(s->options.grammar,s->picks,s->kept,e));
        if(s->first)s->phase=LIE_QSS_RETIRE_FIRST;
        else {++s->rounds;s->phase=LIE_QSS_DONE;p->sample_active=0;}return LIE_OK;
    }
    if(s->phase==LIE_QSS_RETIRE_FIRST) {
        uint32_t ready=0;
        if(s->cache)TRY(lie_cuda_qwen_serial_cache_output_retire(s->cache,s->point,&ready,e));
        else TRY(lie_cuda_qwen_serial_prefill_output_retire(s->prefill,s->point,&ready,e));
        if(ready) {TRY(lie_qser_tail_observe(p,s->point,e));++s->first_tokens;s->phase=LIE_QSS_DONE;p->sample_active=0;}return LIE_OK;
    }
    return LIE_OK;
}
lie_status lie_cuda_qwen_serial_sample_step(lie_cuda_qwen_serial_sample *s,lie_error *e) {
    TRY(checked(s,0,e));s->owner->sample_enter=1;lie_status r=progress(s,e);s->owner->sample_enter=0;return r==LIE_OK?r:poison(s,r);
}
lie_status lie_cuda_qwen_serial_sample_result_get(lie_cuda_qwen_serial_sample *s,lie_cuda_qwen_serial_sample_result *out,lie_error *e) {
    TRY(checked(s,0,e));
    if(s->phase!=LIE_QSS_DONE || s->borrowed || !lie_qser_destination(s->owner,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_sample_result)))
        return fail(e,LIE_INVALID,"Original serial sampling result is unfinished, borrowed or aliased");
    *out=(lie_cuda_qwen_serial_sample_result){s->rows,s->kept,s->emitted,s->first,s->picks,s->point};s->borrowed=1;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_sample_release(lie_cuda_qwen_serial_sample *s,lie_error *e) {
    TRY(checked(s,1,e));
    if(s->phase!=LIE_QSS_DONE && !(s->phase==LIE_QSS_FAILED && s->borrowed))return fail(e,LIE_INVALID,"Original serial sampling result is not releasable");
    s->borrowed=0;
    if(s->phase==LIE_QSS_DONE) {s->phase=LIE_QSS_IDLE;s->cache=NULL;s->prefill=NULL;s->logits=s->guard=(lie_cuda_span){0};
        s->sample_ticket=(lie_cuda_sampling_streams_ticket){0};s->point=(lie_cuda_completion_ticket){0};}
    return LIE_OK;
}
lie_status lie_cuda_qwen_serial_sample_unborrow(lie_cuda_qwen_serial_sample *s,lie_error *e) {
    TRY(checked(s,1,e));
    if(!s->borrowed || (s->phase!=LIE_QSS_DONE && s->phase!=LIE_QSS_FAILED))
        return fail(e,LIE_INVALID,"Original serial sampling has no completed HOST loan to return");
    s->borrowed=0;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_sample_snapshot(lie_cuda_qwen_serial_sample *s,lie_cuda_qwen_serial_sample_status *out,lie_error *e) {
    TRY(checked(s,1,e));lie_cuda_qwen_serial *p=s->owner;
    if(!lie_qser_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_sample_status)))return fail(e,LIE_INVALID,"Invalid original serial sampling status destination");
    *out=(lie_cuda_qwen_serial_sample_status){.phase=p->phase==LIE_QSER_FAILED?LIE_QSS_FAILED:s->phase,.rows=s->rows,.kept=s->kept,.emitted=s->emitted,
        .first=s->first,.borrowed=s->borrowed,.poll_required=p->phase==LIE_QSER_STAGE,.closing=s->closing,.rounds=s->rounds,.first_tokens=s->first_tokens,
        .device_bytes=s->sampling.device+s->mask_sizes.device+s->capture_sizes.device,
        .pinned_bytes=s->sampling.pinned+s->mask_sizes.pinned+s->capture_sizes.pinned,
        .metadata_bytes=s->own.metadata+s->sampling.metadata+s->mask_sizes.metadata+s->capture_sizes.metadata};return LIE_OK;
}
lie_status lie_cuda_qwen_serial_sample_abort(lie_cuda_qwen_serial_sample *s,lie_error *e) {
    TRY(checked(s,1,e));
    /* Only the active consumer may own the bridge at each phase. Retire it
     * first; later consumer aborts see IDLE and never steal its frontier. */
    if(s->capture)TRY(lie_cuda_logprob_capture_abort(s->capture,e));
    if(s->sampler)TRY(lie_cuda_sampling_streams_abort(s->sampler,e));
    if(s->mask)TRY(lie_cuda_grammar_mask_abort(s->mask,e));
    s->owner->sample_enter=1;lie_status r=lie_cuda_qwen_serial_abort(s->owner,e);s->owner->sample_enter=0;if(r!=LIE_OK)return r;
    s->mask_pending=0;s->aborted=1;s->phase=LIE_QSS_FAILED;s->owner->sample_active=0;return LIE_OK;
}
lie_status lie_cuda_qwen_serial_sample_close(lie_cuda_qwen_serial_sample **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing original serial sampling handle");
    lie_cuda_qwen_serial_sample *s=*out;
    if(!s)return LIE_OK;
    TRY(checked(s,1,e));lie_cuda_qwen_serial *p=s->owner;
    if(!lie_qser_destination(p,out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_sample *)) || s->borrowed || s->draft_holds || s->decode_holds ||
       (s->phase!=LIE_QSS_IDLE && s->phase!=LIE_QSS_DONE && s->phase!=LIE_QSS_FAILED))
        return fail(e,LIE_INVALID,"Original serial sampling close retains an active consumer or result loan");
    if((s->phase==LIE_QSS_FAILED || p->phase==LIE_QSER_FAILED) && !s->aborted)TRY(lie_cuda_qwen_serial_sample_abort(s,e));
    s->closing=1;
    TRY(lie_cuda_logprob_capture_close(&s->capture,e));unreserve(p,&s->capture_sizes);
    TRY(lie_cuda_sampling_streams_close(&s->sampler,e));unreserve(p,&s->sampling);
    TRY(lie_cuda_grammar_mask_close(&s->mask,e));unreserve(p,&s->mask_sizes);
    if(s->grammar_held) {TRY(lie_grammar_constraint_release(s->options.grammar,e));s->grammar_held=0;}
    if(s->probabilities_held) {TRY(lie_probabilities_release(s->options.probabilities,e));s->probabilities_held=0;}
    unreserve(p,&s->own);p->sample=NULL;p->sample_active=0;free(s);*out=NULL;return LIE_OK;
}
