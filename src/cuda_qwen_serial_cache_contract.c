/* SPDX-License-Identifier: MIT */
/* Original _resume/_start_from and snapshot_points metadata, no model forward. */
#include "cuda_qwen_serial_internal.h"
#include <stdio.h>
#include <string.h>
static lie_status fail(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static int span(const void *p,size_t n,size_t a) {uintptr_t at=(uintptr_t)p;return at && !(at%a) && n<=UINTPTR_MAX-at;}
static int overlap(const void *a,size_t n,const void *b,size_t m) {uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return x<=y?y-x<n:x-y<m;}
lie_status lie_cuda_qwen_serial_cache_plan(const lie_qwen_model_weights *host,const lie_cuda_qwen_serial_options *o,
    const lie_cuda_qwen_serial_cache_markers *m,lie_cuda_qwen_serial_cache_sizes *out,lie_error *e) {
    if(!span(m,sizeof(*m),_Alignof(lie_cuda_qwen_serial_cache_markers)) || m->abi_version!=1 || m->struct_bytes!=sizeof(*m) ||
       m->assistant_count>2048 || !span(out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_cache_sizes)) || overlap(m,sizeof(*m),out,sizeof(*out)) ||
       (m->opener_count && (!span(m->openers,(size_t)m->opener_count*4,_Alignof(int32_t)) || overlap(m->openers,(size_t)m->opener_count*4,out,sizeof(*out)))) ||
       (m->assistant_count && (!span(m->assistant,(size_t)m->assistant_count*4,_Alignof(int32_t)) || overlap(m->assistant,(size_t)m->assistant_count*4,out,sizeof(*out)))))
        return fail(e,LIE_INVALID,"Invalid original serial cache markers or destination");
    lie_cuda_qwen_serial_sizes owner;lie_status r=lie_cuda_qwen_serial_plan(host,o,0,&owner,e);if(r!=LIE_OK)return r;
    if(overlap(o,sizeof(*o),out,sizeof(*out)))return fail(e,LIE_INVALID,"Original serial cache destination aliases options");
    const lie_qwen_mlx_config *c=lie_qwen_model_weights_config(host);
    if(overlap(c,sizeof(*c),out,sizeof(*out)) || m->opener_count>c->vocab)return fail(e,LIE_INVALID,"Original serial cache markers exceed the model vocabulary");
    for(uint32_t i=0;i<m->opener_count;++i)if(m->openers[i]<0 || (uint32_t)m->openers[i]>=c->vocab)return fail(e,LIE_INVALID,"Original message opener is outside the vocabulary");
    for(uint32_t i=0;i<m->assistant_count;++i)if(m->assistant[i]<0 || (uint32_t)m->assistant[i]>=c->vocab)return fail(e,LIE_INVALID,"Original assistant marker is outside the vocabulary");
    lie_cuda_qwen_serial_kept_sizes kept;
    r=lie_cuda_qwen_serial_kept_plan(host,o,0,owner.resources.state.state.has_mtp,&kept,e);if(r!=LIE_OK)return r;
    lie_cuda_qwen_serial_cache_sizes s={.metadata_bytes=sizeof(lie_cuda_qwen_serial_cache)+(uint64_t)o->resources.capacity*((LIE_QSER_KEEP_SERIAL+1)*4+1)+
        (uint64_t)m->opener_count*4+(uint64_t)m->assistant_count*4,
        .kept_peak_device_bytes=(LIE_QSER_KEEP_SERIAL+1)*kept.device_bytes,.kept_peak_metadata_bytes=(LIE_QSER_KEEP_SERIAL+1)*kept.metadata_bytes};
    if(kept.device_bytes>UINT64_MAX/(LIE_QSER_KEEP_SERIAL+1) || s.metadata_bytes>SIZE_MAX ||
       s.kept_peak_device_bytes>o->resources.device_budget_bytes-owner.device_bytes ||
       s.metadata_bytes>o->resources.metadata_budget_bytes-owner.metadata_bytes ||
       s.kept_peak_metadata_bytes>o->resources.metadata_budget_bytes-owner.metadata_bytes-s.metadata_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Original serial cache exceeds its four-prefix/inflight envelope");
    *out=s;return LIE_OK;
}
uint32_t lie_qser_cache_longest(const lie_qser_cache_entry *entries,const uint32_t *order,uint32_t count,const int32_t *ids,uint32_t rows) {
    uint32_t best=UINT32_MAX;
    for(uint32_t i=0;i<count;++i) {uint32_t at=order[i];const lie_qser_cache_entry *q=entries+at;
        if(q->count<rows && (!q->count || !memcmp(ids,q->ids,(size_t)q->count*4)) && (best==UINT32_MAX || q->count>entries[best].count))best=at;
    }
    return best;
}
uint32_t lie_qser_cache_ancestors(const lie_qser_cache_entry *entries,const uint32_t *order,uint32_t count,uint32_t hit,uint32_t *out) {
    if(hit==UINT32_MAX)return 0;
    const lie_qser_cache_entry *selected=entries+hit;
    uint32_t n=0;
    for(uint32_t i=0;i<count;++i) {const lie_qser_cache_entry *q=entries+order[i];
        if(q->count<selected->count && (!q->count || !memcmp(selected->ids,q->ids,(size_t)q->count*4)))out[n++]=order[i];
    }
    out[n++]=hit;return n;
}
lie_status lie_qser_cache_points(const lie_cuda_qwen_serial_cache_markers *m,const int32_t *ids,uint32_t n,
    uint8_t *match,size_t bytes,int64_t out[2],uint32_t *count,lie_error *e) {
    if(!m || !ids || !n || !out || !count || (m->opener_count && !m->openers) || (m->assistant_count && !m->assistant))
        return fail(e,LIE_INVALID,"Missing original snapshot-point metadata");
    uint32_t second=0,found=0,last=0;
    for(uint32_t i=0;i<n;++i) {
        uint32_t opener=0;for(uint32_t j=0;j<m->opener_count;++j)if(ids[i]==m->openers[j]) {opener=1;break;}
        if(opener && ++found==2)second=i;
    }
    last=second;uint32_t k=m->assistant_count;
    if(k && n>=k) {
        uint32_t rows=n-k+1;if(!match || bytes<rows)return fail(e,LIE_RESOURCE_LIMIT,"Original assistant-match mask exceeds admitted metadata");
        memset(match,1,rows);
        /* Original NumPy hit &= each header column, then flatnonzero. */
        for(uint32_t j=0;j<k;++j)for(uint32_t i=0;i<rows;++i)match[i]&=(uint8_t)(ids[i+j]==m->assistant[j]);
        for(uint32_t i=1;i<rows;++i)if(match[i])last=i>last?i:last;
    }
    uint32_t result=0;
    if(second>=LIE_QSER_MIN_GAP && second<n)out[result++]=second;
    if(last>=LIE_QSER_MIN_GAP && last<n && (!result || last-(uint32_t)out[result-1]>=LIE_QSER_MIN_GAP))out[result++]=last;
    *count=result;return LIE_OK;
}
