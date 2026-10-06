/* SPDX-License-Identifier: MIT */
/* Original TensorFold17c73e18 sample_streams grouping; see TensorFold-LICENSE. */
#include "lie/sampling_groups.h"
#include <math.h>
#include <stdio.h>
static lie_status fail(lie_error *e,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID;}
static int span(const void *p,size_t n,size_t alignment) {
    uintptr_t at=(uintptr_t)p;return p && !(at%alignment) && n<=UINTPTR_MAX-at;
}
static int overlap(const void *a,size_t n,const void *b,size_t m) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return x<=y?y-x<n:x-y<m;
}
lie_status lie_sampling_groups_plan(const lie_sampling_groups_args *a,lie_sampling_groups *out,lie_error *e) {
    if(!a || (uintptr_t)a%_Alignof(lie_sampling_groups_args) || !out || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) ||
       !a->streams || a->streams>LIE_DRAFT_MAX_SLOTS || a->source_rows>65535 || !a->vocabulary || a->vocabulary>INT32_MAX ||
       !span(a->starts,(size_t)(a->streams+1)*4,_Alignof(int32_t)) ||
       !span(a->sampling,(size_t)a->streams*sizeof(*a->sampling),_Alignof(lie_draft_sampling)) || !span(out,sizeof(*out),_Alignof(lie_sampling_groups)) ||
       overlap(out,sizeof(*out),a,sizeof(*a)) || overlap(out,sizeof(*out),a->starts,(size_t)(a->streams+1)*4) ||
       overlap(out,sizeof(*out),a->sampling,(size_t)a->streams*sizeof(*a->sampling)))return fail(e,"Invalid original sampling groups");
    lie_sampling_groups result={.streams=a->streams};
    for(uint32_t i=0;i<=a->streams;++i) {
        if(a->starts[i]<0 || (uint32_t)a->starts[i]>a->source_rows || (i && a->starts[i]<a->starts[i-1]))return fail(e,"Invalid sampling stream boundaries");
        result.starts[i]=(uint32_t)a->starts[i];
    }
    for(uint32_t stream=0;stream<a->streams;++stream) {
        const lie_draft_sampling *s=a->sampling+stream;
        if(s->present>1 || (s->present && (!isfinite(s->options.temperature) || !isfinite(s->options.top_p) || s->options.top_p<0 ||
           s->options.top_p>1 || !isfinite(s->min_p) || s->min_p<0)))return fail(e,"Invalid stream sampling configuration");
        int greedy=!s->present || s->options.temperature<=0;
        if(!greedy && !s->options.top_k) {result.nucleus[result.nucleus_count++]=stream;continue;}
        uint64_t width=greedy?0:(uint64_t)s->options.top_k+8;
        uint32_t count=greedy?0:width>a->vocabulary?a->vocabulary:(uint32_t)width,group=0;
        while(group<result.groups && result.group[group].candidates!=count)++group;
        if(group==result.groups) {result.group[group].candidates=count;++result.groups;}
        lie_sampling_group *g=result.group+group;
        g->members[g->count++]=stream;g->rows+=result.starts[stream+1]-result.starts[stream];g->row_offsets[g->count]=g->rows;
    }
    *out=result;return LIE_OK;
}
