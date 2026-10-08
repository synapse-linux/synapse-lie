/* SPDX-License-Identifier: MIT */
/* HOST collector translated from TensorFold17c73e18 engine/probabilities.py.
 * TensorFold contributors' MIT notice: third_party/TensorFold-LICENSE. */
#include "lie/probabilities.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
struct lie_probabilities {
    lie_probabilities_options options;
    size_t bytes;
    uint32_t top,stored,holds;
    lie_probability_row *rows;
    int64_t *ids;
    float *values;
    uint32_t *present;
};
static lie_status fail(lie_error *e,lie_status r,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return r;
}
static int overlap(const void *a,size_t n,const void *b,size_t m) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return n && m && (x<=y?y-x<n:x-y<m);
}
static int external(lie_probabilities *p,const void *v,uint64_t bytes,size_t align) {
    uintptr_t at=(uintptr_t)v;
    return bytes<=SIZE_MAX && (!bytes || (v && !(at%align) && bytes<=UINTPTR_MAX-at)) && !overlap(p,p->bytes,v,(size_t)bytes);
}
lie_status lie_probabilities_plan(const lie_probabilities_options *o,size_t *bytes,lie_error *e) {
    if(!o || !bytes || o->abi_version!=LIE_PROBABILITIES_ABI || o->struct_bytes!=sizeof(*o) || !o->count || !o->vocabulary ||
       o->vocabulary>INT32_MAX || o->start>UINT64_MAX-o->count)
        return fail(e,LIE_INVALID,"Invalid original probability collector geometry");
    uint32_t top=o->top<o->vocabulary?o->top:o->vocabulary;
    uint64_t total=sizeof(lie_probabilities)+(uint64_t)o->count*(sizeof(lie_probability_row)+4);
    if((uint64_t)o->count*top>(UINT64_MAX-total)/12)return fail(e,LIE_RESOURCE_LIMIT,"Probability alternatives exceed bounded metadata");
    total+=(uint64_t)o->count*top*12;
    if(total>SIZE_MAX || total>o->metadata_budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Probability collector exceeds metadata budget");
    *bytes=(size_t)total;return LIE_OK;
}
lie_status lie_probabilities_create(const lie_probabilities_options *o,lie_probabilities **out,lie_error *e) {
    if(!out || *out)return fail(e,LIE_INVALID,"Invalid probability collector destination");
    size_t bytes;lie_status r=lie_probabilities_plan(o,&bytes,e);if(r!=LIE_OK)return r;
    if(overlap(out,sizeof(*out),o,sizeof(*o)))return fail(e,LIE_INVALID,"Probability destination overlaps options");
    lie_probabilities *p=calloc(1,bytes);if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original probability collector");
    p->options=*o;p->bytes=bytes;p->top=o->top<o->vocabulary?o->top:o->vocabulary;
    p->rows=(lie_probability_row *)(p+1);p->ids=(int64_t *)(p->rows+o->count);
    p->values=(float *)(p->ids+(size_t)o->count*p->top);p->present=(uint32_t *)(p->values+(size_t)o->count*p->top);
    *out=p;return LIE_OK;
}
lie_status lie_probabilities_add(lie_probabilities *p,const lie_probability_observation *observations,uint32_t n,lie_error *e) {
    if(!p || !external(p,observations,(uint64_t)n*sizeof(*observations),_Alignof(lie_probability_observation)))
        return fail(e,LIE_INVALID,"Invalid completed probability observations");
    for(uint32_t i=0;i<n;++i) {
        const lie_probability_observation *s=observations+i;
        if(s->position<p->options.start || s->position-p->options.start>=p->options.count)continue;
        if(s->values_count>p->top || !external(p,s->top_values,(uint64_t)s->values_count*4,_Alignof(float)))
            return fail(e,LIE_INVALID,"Invalid completed alternative probability values");
        if(!isfinite(s->logprob))return fail(e,LIE_BACKEND_FAILED,"Target log probabilities are not finite");
        for(uint32_t j=0;j<s->values_count;++j)if(!isfinite(s->top_values[j]))return fail(e,LIE_BACKEND_FAILED,"Target log probabilities are not finite");
        if(s->ids_count!=s->values_count || !external(p,s->top_ids,(uint64_t)s->ids_count*8,_Alignof(int64_t)))
            return fail(e,LIE_INVALID,"Original alternative IDs and scores need equal strict counts");
        uint32_t at=(uint32_t)(s->position-p->options.start);lie_probability_row *old=p->rows+at;
        if(p->present[at]) {
            if(old->token!=s->token || old->logprob!=s->logprob || old->top_count!=s->ids_count)
                return fail(e,LIE_BACKEND_FAILED,"A replay changed the target log probabilities");
            for(uint32_t j=0;j<s->ids_count;++j)if(old->top_ids[j]!=s->top_ids[j] || old->top_values[j]!=s->top_values[j])
                return fail(e,LIE_BACKEND_FAILED,"A replay changed the target log probabilities");
        }
        int64_t *ids=p->ids+(size_t)at*p->top;float *values=p->values+(size_t)at*p->top;
        if(s->ids_count){memcpy(ids,s->top_ids,(size_t)s->ids_count*8);memcpy(values,s->top_values,(size_t)s->values_count*4);}
        *old=(lie_probability_row){s->position,s->token,s->logprob,s->ids_count,ids,values};
        if(!p->present[at]){p->present[at]=1;++p->stored;}
    }
    return LIE_OK;
}
lie_status lie_probabilities_emitted(lie_probabilities *p,const int32_t *tokens,uint32_t n,const lie_probability_row **out,lie_error *e) {
    if(!p || n>p->options.count || !external(p,tokens,(uint64_t)n*4,_Alignof(int32_t)) ||
       !external(p,out,sizeof(*out),_Alignof(lie_probability_row *)) || overlap(out,sizeof(*out),tokens,(size_t)n*4))
        return fail(e,LIE_INVALID,"Invalid emitted probability result");
    for(uint32_t i=0;i<n;++i)if(!p->present[i])return fail(e,LIE_BACKEND_FAILED,"An emitted target probability position is missing");
    for(uint32_t i=0;i<n;++i)if(p->rows[i].token!=tokens[i])return fail(e,LIE_BACKEND_FAILED,"Target probabilities do not match emitted tokens");
    *out=p->rows;return LIE_OK;
}
lie_status lie_probabilities_snapshot(lie_probabilities *p,lie_probabilities_status *out,lie_error *e) {
    if(!p || !external(p,out,sizeof(*out),_Alignof(lie_probabilities_status)))return fail(e,LIE_INVALID,"Invalid probability collector snapshot");
    *out=(lie_probabilities_status){p->options.start,p->options.count,p->options.top,p->top,p->stored,p->holds,p->bytes};return LIE_OK;
}
lie_status lie_probabilities_hold(lie_probabilities *p,lie_error *e) {
    if(!p || p->holds==UINT32_MAX)return fail(e,LIE_INVALID,"Probability collector retention exceeds its bounded count");
    ++p->holds;return LIE_OK;
}
lie_status lie_probabilities_vocabulary(lie_probabilities *p,uint32_t *out,lie_error *e) {
    if(!p || !external(p,out,sizeof(*out),_Alignof(uint32_t)))return fail(e,LIE_INVALID,"Invalid probability vocabulary destination");
    *out=p->options.vocabulary;return LIE_OK;
}
lie_status lie_probabilities_release(lie_probabilities *p,lie_error *e) {
    if(!p || !p->holds)return fail(e,LIE_INVALID,"Probability collector is not retained");
    --p->holds;return LIE_OK;
}
lie_status lie_probabilities_close(lie_probabilities **out,lie_error *e) {
    if(!out)return fail(e,LIE_INVALID,"Missing probability collector close destination");
    lie_probabilities *p=*out;if(!p)return LIE_OK;
    if(p->holds)return fail(e,LIE_INVALID,"Probability collector still has retained providers");
    free(p);*out=NULL;return LIE_OK;
}
