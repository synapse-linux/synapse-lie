/* SPDX-License-Identifier: MIT */
/* Shared inference admission/lifetimes for original raw-target probabilities.
 * No HTTP/client policy; all capture profiles use this existing completion. */
#include "cuda_qwen_collective_internal.h"
#include <stdio.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
static lie_status fail(lie_error *e,lie_status r,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return r;}
lie_status lie_qcol_logprob_unbind(lie_cuda_qwen_collective *p,uint32_t slot,lie_error *e) {
    uint32_t bit=1u<<slot;
    if(p->capture_retained&bit){TRY(lie_cuda_logprob_capture_release(p->logprob_slots[slot],e));p->capture_retained&=~bit;}
    if(p->probability_retained&bit){TRY(lie_probabilities_release(p->probabilities[slot],e));p->probability_retained&=~bit;}
    p->logprob_slots[slot]=NULL;p->probabilities[slot]=NULL;return LIE_OK;
}
static lie_status close_profile(lie_cuda_qwen_collective *p,uint32_t i,lie_error *e) {
    if(!p->logprob_profiles[i])return LIE_OK;
    TRY(lie_cuda_logprob_capture_close(p->logprob_profiles+i,e));
    p->sizes.device_bytes-=p->logprob_sizes[i].device_bytes;p->sizes.pinned_bytes-=p->logprob_sizes[i].pinned_bytes;p->sizes.metadata_bytes-=p->logprob_sizes[i].metadata_bytes;
    p->logprob_sizes[i]=(lie_cuda_logprob_capture_sizes){0};p->logprob_bundles[i]=NULL;return LIE_OK;
}
lie_status lie_qcol_logprobs_close(lie_cuda_qwen_collective *p,lie_error *e) {
    if(p->active_capture){TRY(lie_cuda_logprob_capture_abort(p->active_capture,e));p->active_capture=NULL;}
    for(uint32_t i=0;i<p->options.slots;++i)TRY(lie_qcol_logprob_unbind(p,i,e));
    for(uint32_t i=0;i<LIE_QCOL_SLOTS;++i)TRY(close_profile(p,i,e));
    return LIE_OK;
}
lie_status lie_cuda_qwen_requests_probabilities_bind(lie_cuda_qwen_collective *p,uint32_t slot,lie_probabilities *collector,const lie_cuda_logprob_lse_bundle *bundle,lie_error *e) {
    TRY(lie_qcol_owner(p,0,e));
    if(slot>=p->options.slots || p->phase!=LIE_QCOL_IDLE || lie_qcol_request_active(p) || p->warm_active || p->active_capture)
        return fail(e,LIE_INVALID,"Original probability binding requires exclusive request admission");
    lie_qwen_request_slot_status state;TRY(lie_qwen_request_policy_slot(p->policy,slot,&state,e));
    if(state.phase!=LIE_QWEN_REQUEST_SLOT_FREE && state.phase!=LIE_QWEN_REQUEST_SLOT_RESERVED &&
       !(state.phase==LIE_QWEN_REQUEST_SLOT_FILLING && p->positions[slot]==p->cached[slot]))
        return fail(e,LIE_INVALID,"Original probability binding requires an unused physical slot");
    if(!collector){if(bundle)return fail(e,LIE_INVALID,"Unbound probabilities cannot retain a kernel bundle");return lie_qcol_logprob_unbind(p,slot,e);}
    if(p->grammars[slot])return fail(e,LIE_INVALID,"Original logprobs cannot be combined with structured output");
    if(!bundle || bundle->columns!=p->c->vocab)return fail(e,LIE_INVALID,"Original probability bundle differs from model vocabulary");
    lie_probabilities_status s;uint32_t V;TRY(lie_probabilities_snapshot(collector,&s,e));TRY(lie_probabilities_vocabulary(collector,&V,e));
    if(V!=p->c->vocab)return fail(e,LIE_INVALID,"Original probability collector differs from model vocabulary");
    uint32_t i=0;
    while(i<LIE_QCOL_SLOTS && (!p->logprob_profiles[i] || p->logprob_sizes[i].top!=s.top || p->logprob_bundles[i]!=bundle))++i;
    if(i==LIE_QCOL_SLOTS) {
        for(i=0;i<LIE_QCOL_SLOTS;++i) {
            if(!p->logprob_profiles[i])break;
            uint32_t used=0;for(uint32_t j=0;j<p->options.slots;++j)used|=p->logprob_slots[j]==p->logprob_profiles[i];
            if(!used){TRY(close_profile(p,i,e));break;}
        }
        if(i==LIE_QCOL_SLOTS)return fail(e,LIE_RESOURCE_LIMIT,"Original probability profile registry is full");
        lie_cuda_logprob_capture_options o={.abi_version=1,.struct_bytes=sizeof(o),.columns=V,.top=s.top,.max_tokens=p->options.depth+1,
            .max_source_rows=p->options.slots*(p->options.depth+1),.device_budget_bytes=p->options.device_budget_bytes-p->sizes.device_bytes,
            .pinned_budget_bytes=p->options.pinned_budget_bytes-p->sizes.pinned_bytes,.metadata_budget_bytes=p->options.metadata_budget_bytes-p->sizes.metadata_bytes};
        lie_status r=lie_cuda_logprob_capture_create(p->memory,p->completion,&o,bundle,p->logprob_profiles+i,e);
        if(r!=LIE_OK){if(p->logprob_profiles[i])p->phase=LIE_QCOL_FAILED;return r;}
        TRY(lie_cuda_logprob_capture_sizes_get(p->logprob_profiles[i],p->logprob_sizes+i,e));p->logprob_bundles[i]=bundle;
        p->sizes.device_bytes+=p->logprob_sizes[i].device_bytes;p->sizes.pinned_bytes+=p->logprob_sizes[i].pinned_bytes;p->sizes.metadata_bytes+=p->logprob_sizes[i].metadata_bytes;
    }
    lie_cuda_logprob_capture *capture=p->logprob_profiles[i];
    TRY(lie_cuda_logprob_capture_binding(capture,p->memory,p->completion,V,1,1,collector,e));
    if(p->probabilities[slot]==collector && p->logprob_slots[slot]==capture)return LIE_OK;
    lie_status r=lie_qcol_logprob_unbind(p,slot,e);if(r!=LIE_OK){p->phase=LIE_QCOL_FAILED;return r;}
    TRY(lie_probabilities_hold(collector,e));p->probabilities[slot]=collector;p->probability_retained|=1u<<slot;
    r=lie_cuda_logprob_capture_hold(capture,e);
    if(r!=LIE_OK){lie_error cleanup={0};lie_status released=lie_qcol_logprob_unbind(p,slot,&cleanup);
        if(released!=LIE_OK){p->phase=LIE_QCOL_FAILED;if(e)*e=cleanup;return released;}return r;}
    p->logprob_slots[slot]=capture;p->capture_retained|=1u<<slot;return LIE_OK;
}
lie_status lie_cuda_qwen_requests_logprob_resources(lie_cuda_qwen_collective *p,lie_cuda_qwen_logprob_resources *out,lie_error *e) {
    TRY(lie_qcol_owner(p,1,e));uintptr_t at=(uintptr_t)out,base=(uintptr_t)p;
    if(!out || at%_Alignof(lie_cuda_qwen_logprob_resources) || sizeof(*out)>UINTPTR_MAX-at ||
       (at<=base?base-at<sizeof(*out):at-base<sizeof(*p)))return fail(e,LIE_INVALID,"Invalid original logprob resources destination");
    lie_cuda_qwen_logprob_resources s={.active=p->active_capture!=NULL};
    for(uint32_t i=0;i<LIE_QCOL_SLOTS;++i)if(p->logprob_profiles[i]) {
        ++s.profiles;s.device_bytes+=p->logprob_sizes[i].device_bytes;s.pinned_bytes+=p->logprob_sizes[i].pinned_bytes;s.metadata_bytes+=p->logprob_sizes[i].metadata_bytes;
        s.incomplete_profiles+=p->logprob_sizes[i].maximum_tokens==0;
        lie_cuda_logprob_capture_status capture;TRY(lie_cuda_logprob_capture_snapshot(p->logprob_profiles[i],&capture,e));
        if(capture.captures>UINT64_MAX-s.captures || capture.chunks>UINT64_MAX-s.chunks || capture.host_frontiers>UINT64_MAX-s.host_frontiers)
            return fail(e,LIE_RESOURCE_LIMIT,"Original probability capture counters overflow");
        s.captures+=capture.captures;s.chunks+=capture.chunks;s.host_frontiers+=capture.host_frontiers;
    }
    for(uint32_t i=0;i<p->options.slots;++i)if(p->probabilities[i]) {
        ++s.bindings;uint32_t duplicate=0;for(uint32_t j=0;j<i;++j)duplicate|=p->probabilities[i]==p->probabilities[j];
        if(!duplicate){lie_probabilities_status collector;TRY(lie_probabilities_snapshot(p->probabilities[i],&collector,e));
            if(collector.metadata_bytes>UINT64_MAX-s.borrowed_collector_metadata_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Borrowed probability metadata bytes overflow");
            s.borrowed_collector_metadata_bytes+=collector.metadata_bytes;}
    }
    *out=s;return LIE_OK;
}
