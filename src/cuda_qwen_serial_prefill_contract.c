/* SPDX-License-Identifier: MIT */
/* Original prefill clone peak and immutable prompt ownership; metadata only. */
#include "cuda_qwen_serial_internal.h"
#include <stdio.h>
static lie_status fail(lie_error *e,lie_status r,const char *s) {if(e)snprintf(e->message,sizeof(e->message),"%s",s);return r;}
static int span(const void *p,size_t n,size_t a) {uintptr_t at=(uintptr_t)p;return at && !(at%a) && n<=UINTPTR_MAX-at;}
static int overlap(const void *a,size_t n,const void *b,size_t m) {uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return x<=y?y-x<n:x-y<m;}
lie_status lie_cuda_qwen_serial_prefill_plan(const lie_qwen_model_weights *host,const lie_cuda_qwen_serial_options *o,
    uint32_t twin,uint32_t rows,uint32_t stops,lie_cuda_qwen_serial_prefill_sizes *out,lie_error *e) {
    if(!span(o,sizeof(*o),_Alignof(lie_cuda_qwen_serial_options)) || !span(out,sizeof(*out),_Alignof(lie_cuda_qwen_serial_prefill_sizes)) ||
       overlap(o,sizeof(*o),out,sizeof(*out)) || !rows || rows>o->resources.capacity)
        return fail(e,LIE_INVALID,"Invalid original serial prefill admission");
    lie_cuda_qwen_serial_sizes owner;lie_status r=lie_cuda_qwen_serial_plan(host,o,twin,&owner,e);if(r!=LIE_OK)return r;
    const lie_qwen_mlx_config *c=lie_qwen_model_weights_config(host);
    if(overlap(c,sizeof(*c),out,sizeof(*out)))return fail(e,LIE_INVALID,"Original serial prefill destination aliases model configuration");
    lie_cuda_qwen_serial_prefill_sizes s={.logits_bytes=(uint64_t)c->vocab*2,.last_streams_bytes=(uint64_t)c->hidden*c->hc_streams*2,
        .metadata_bytes=sizeof(lie_cuda_qwen_serial_prefill)+(uint64_t)rows*4+(uint64_t)stops*4};
    if(s.last_streams_bytes>(UINT64_MAX-s.logits_bytes)/2)return fail(e,LIE_RESOURCE_LIMIT,"Original serial prefill clone peak overflows");
    s.device_bytes=s.logits_bytes+2*s.last_streams_bytes;
    if(s.device_bytes>SIZE_MAX || s.metadata_bytes>SIZE_MAX ||
       s.device_bytes>o->resources.device_budget_bytes-owner.device_bytes ||
       s.metadata_bytes>o->resources.metadata_budget_bytes-owner.metadata_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Original serial prefill exceeds its complete controller envelope");
    *out=s;return LIE_OK;
}
lie_status lie_qser_prefill_piece_plan(uint32_t rows,uint32_t prefill_rows,uint32_t start,uint32_t has_keep,uint32_t keep_at,
    const uint32_t *stops,uint32_t count,lie_qser_prefill_piece *out,lie_error *e) {
    if(!rows || !prefill_rows || start>=rows || has_keep>1 || (has_keep && keep_at>rows) ||
       !span(out,sizeof(*out),_Alignof(lie_qser_prefill_piece)) ||
       (count && (!span(stops,(size_t)count*4,_Alignof(uint32_t)) || overlap(stops,(size_t)count*4,out,sizeof(*out)))))
        return fail(e,LIE_INVALID,"Invalid original serial prefill piece metadata");
    uint32_t next=rows;
    for(uint32_t i=0;i<count;++i) {
        if(!stops[i] || stops[i]>=rows || (i && stops[i]<=stops[i-1]))return fail(e,LIE_INVALID,"Original serial prefill stops are not normalized");
        if(stops[i]>start && next==rows)next=stops[i];
    }
    uint64_t bound=(uint64_t)start+prefill_rows;uint32_t end=bound<next?(uint32_t)bound:next,is_stop=next!=rows && end==next;
    if(has_keep && start<keep_at && keep_at<end && is_stop) {end=keep_at;is_stop=0;}
    uint32_t point=has_keep && start<keep_at && keep_at<=end?keep_at:is_stop?end:0;
    uint32_t ahead=rows-end;if(ahead>prefill_rows)ahead=prefill_rows;
    *out=(lie_qser_prefill_piece){end,point,ahead};return LIE_OK;
}
