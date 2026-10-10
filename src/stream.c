/* SPDX-License-Identifier: MIT */
/* Frozen TensorFold17c73e18 cuda.streams.Stream control; HOST metadata only. */
#include "lie/stream.h"
#include <limits.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define TRY(x) do {lie_status r_=(x);if(r_!=LIE_OK)return r_;} while(0)
_Static_assert(sizeof(double)==8 && FLT_RADIX==2 && DBL_MANT_DIG==53 && DBL_MAX_EXP==1024,
               "Original Stream statistics require IEEE binary64");
struct lie_stream {
    lie_stream_options options;size_t bytes;
    lie_copy_index *copies;size_t copy_bytes;uint32_t copy_match;
    int32_t *prompt,*out,*context,*committed,*owed,*proposals,*window,*fresh;
    uint32_t out_n,context_n,committed_n,owed_at,owed_n,proposal_n,started,done,error,held,callback;
    uint64_t started_ns,finished_ns;
    lie_stream_stats own,carry;uint32_t has_carry;
    double prefill_s;uint32_t prefill_accounted;
    lie_stream_original_stats original_carry;
};
static lie_status fail(lie_error *e,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID;}
static int loan(const void *p,size_t n,size_t align) {uintptr_t at=(uintptr_t)p;return !n || (p && at%align==0 && n<=UINTPTR_MAX-at);}
static int overlap(const void *a,size_t n,const void *b,size_t m) {uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return n && m && (x<=y?y-x<n:x-y<m);}
static int external(lie_stream *p,const void *v,size_t n,size_t align) {
    return loan(v,n,align) && !overlap(v,n,p,p->bytes) && !overlap(v,n,p->copies,p->copy_bytes);
}
static lie_status owner(lie_stream *p,lie_error *e) {return p && !p->callback?LIE_OK:fail(e,"Missing or callback-active request stream");}
static int tokens(lie_stream *p,const int32_t *v,uint32_t n) {
    if(!external(p,v,(size_t)n*4,4))return 0;
    for(uint32_t i=0;i<n;++i)if(v[i]<0 || (uint32_t)v[i]>=p->options.vocabulary)return 0;
    return 1;
}
lie_status lie_stream_plan(const lie_stream_options *o,size_t *out,lie_error *e) {
    if(!o || !out || o->abi_version!=1 || o->struct_bytes!=sizeof(*o) || !o->prompt_rows || !o->count ||
       o->depth>=65535 || !o->vocabulary || o->vocabulary>INT32_MAX || o->draft>1 || o->stop_eos>1 ||
       (uint64_t)o->prompt_rows+o->count>UINT32_MAX)return fail(e,"Invalid original stream admission");
    uint64_t n=sizeof(lie_stream)+(2*(uint64_t)o->prompt_rows+4*(uint64_t)o->count+3*(uint64_t)o->depth+2)*4;
    if(n>SIZE_MAX || n>o->metadata_budget_bytes)return fail(e,"Original stream exceeds metadata budget");
    *out=(size_t)n;return LIE_OK;
}
lie_status lie_stream_create(const lie_stream_options *o,lie_stream **out,lie_error *e) {
    if(!loan(out,sizeof(*out),_Alignof(lie_stream *)) || *out)return fail(e,"Invalid original stream result");
    size_t bytes;TRY(lie_stream_plan(o,&bytes,e));
    if(!loan(o->prompt,(size_t)o->prompt_rows*4,4) || overlap(out,sizeof(*out),o,sizeof(*o)) ||
       overlap(out,sizeof(*out),o->prompt,(size_t)o->prompt_rows*4))return fail(e,"Invalid original prompt loan");
    for(uint32_t i=0;i<o->prompt_rows;++i)if(o->prompt[i]<0 || (uint32_t)o->prompt[i]>=o->vocabulary)return fail(e,"Prompt token is outside vocabulary");
    lie_stream *p=calloc(1,bytes);if(!p)return fail(e,"Cannot allocate original stream metadata");
    p->options=*o;p->bytes=bytes;p->prompt=(int32_t *)(p+1);p->out=p->prompt+o->prompt_rows;
    p->context=p->out+o->count;p->committed=p->context+o->prompt_rows+o->count;p->owed=p->committed+o->count;
    p->proposals=p->owed+o->count;p->window=p->proposals+o->depth;p->fresh=p->window+o->depth+1;
    memcpy(p->prompt,o->prompt,(size_t)o->prompt_rows*4);p->options.prompt=p->prompt;*out=p;return LIE_OK;
}
static lie_copy_index_options copy_options(const lie_stream_options *o,uint32_t min_match,size_t budget) {
    return (lie_copy_index_options){LIE_COPY_INDEX_ABI,sizeof(lie_copy_index_options),o->prompt_rows+o->count,min_match,
        o->depth>min_match?o->depth:min_match,budget};
}
lie_status lie_stream_copy_plan(const lie_stream_options *o,uint32_t min_match,size_t *out,lie_error *e) {
    if(!out)return fail(e,"Missing original copy Stream size result");
    size_t base;TRY(lie_stream_plan(o,&base,e));
    if(!o->draft || !min_match)return fail(e,"Original copy drafting requires a drafting Stream and positive match length");
    lie_copy_index_options index=copy_options(o,min_match,o->metadata_budget_bytes-base);size_t extra;
    TRY(lie_copy_index_plan(&index,&extra,e));*out=base+extra;return LIE_OK;
}
lie_status lie_stream_copy_prepare(lie_stream *p,uint32_t min_match,lie_error *e) {
    TRY(owner(p,e));if(p->started || p->done || p->held || p->copies)return fail(e,"Original copy index requires an unstarted unretained Stream");
    size_t total;TRY(lie_stream_copy_plan(&p->options,min_match,&total,e));
    lie_copy_index_options index=copy_options(&p->options,min_match,p->options.metadata_budget_bytes-p->bytes);
    TRY(lie_copy_index_create(&index,&p->copies,e));p->copy_bytes=total-p->bytes;p->copy_match=min_match;return LIE_OK;
}
lie_status lie_stream_resources_get(lie_stream *p,lie_stream_resources *out,lie_error *e) {
    TRY(owner(p,e));if(!external(p,out,sizeof(*out),_Alignof(lie_stream_resources)))return fail(e,"Invalid original Stream resource result");
    lie_stream_resources r={.metadata_bytes=p->bytes+p->copy_bytes};
    if(p->copies)TRY(lie_copy_index_snapshot(p->copies,&r.copies,e));
    *out=r;return LIE_OK;
}
lie_status lie_stream_copy_propose(lie_stream *p,const int32_t *fresh,uint32_t n,uint32_t room,const int32_t **out,uint32_t *count,lie_error *e) {
    TRY(owner(p,e));
    if(!p->started || p->done || !n || n>p->options.depth+1 || n>p->options.count-p->out_n || room>p->options.depth ||
       room>p->options.count-p->out_n-n || !tokens(p,fresh,n) ||
       !external(p,out,sizeof(*out),_Alignof(int32_t *)) || !external(p,count,sizeof(*count),_Alignof(uint32_t)) ||
       overlap(out,sizeof(*out),count,sizeof(*count)) || overlap(out,sizeof(*out),fresh,(size_t)n*4) || overlap(count,sizeof(*count),fresh,(size_t)n*4))
        return fail(e,"Invalid original temporary copy context");
    if(!p->copies || !room){*out=NULL;*count=0;return LIE_OK;}
    memcpy(p->context+p->context_n,fresh,(size_t)n*4);
    uint32_t proposed;const int32_t *proposal;
    TRY(lie_copy_index_propose(p->copies,p->context,p->context_n+n,room>p->copy_match?room:p->copy_match,&proposal,&proposed,e));
    /* context_n never changes: Python removes the temporary fresh suffix
     * after querying. The retained index DOES keep these newly indexed grams. */
    *out=proposal;*count=proposed<room?proposed:room;return LIE_OK;
}
lie_status lie_stream_start(lie_stream *p,uint64_t now,lie_error *e) {
    TRY(owner(p,e));if(p->started || p->done)return fail(e,"Original stream has already started");
    memcpy(p->context,p->prompt,(size_t)p->options.prompt_rows*4);p->context_n=p->options.prompt_rows;p->started=1;p->started_ns=now;return LIE_OK;
}
lie_status lie_stream_take(lie_stream *p,const int32_t *new,uint32_t n,const int32_t *eos,uint32_t eos_n,uint64_t now,lie_error *e) {
    TRY(owner(p,e));
    if(!p->started || p->done || !n || n>p->options.depth+1 || n>p->options.count-p->out_n || now<p->started_ns ||
       !tokens(p,new,n) || !tokens(p,eos,eos_n))return fail(e,"Invalid original stream output cohort");
    memcpy(p->out+p->out_n,new,(size_t)n*4);p->out_n+=n;
    memcpy(p->context+p->context_n,new,(size_t)n*4);p->context_n+=n;p->own.accepted+=n-1;
    memcpy(p->fresh,new,(size_t)n*4);uint32_t k=p->owed_n-p->owed_at;if(k>n)k=n;
    if(k && memcmp(p->fresh,p->owed+p->owed_at,(size_t)k*4))p->error=1;
    p->owed_at+=k;uint32_t stop=0;
    if(p->options.emit && n>k){p->callback=1;stop=p->options.emit(p->options.user,p->fresh+k,n-k)!=0;p->callback=0;}
    uint32_t end=0;if(p->options.stop_eos)for(uint32_t i=0;i<eos_n;++i)end|=p->out[p->out_n-1]==eos[i];
    if(p->error || stop || p->out_n>=p->options.count || end){p->done=1;p->finished_ns=now;}
    return LIE_OK;
}
lie_status lie_stream_counted(lie_stream *p,uint32_t rows,lie_error *e) {
    TRY(owner(p,e));if(!p->started || p->done || !rows || rows>p->options.depth+1)return fail(e,"Invalid original verified row count");
    ++p->own.rounds;p->own.drafted+=rows-1;if(!p->own.min_rows || rows<p->own.min_rows)p->own.min_rows=rows;return LIE_OK;
}
lie_status lie_stream_commit(lie_stream *p,const int32_t *v,uint32_t n,lie_error *e) {
    TRY(owner(p,e));if(!p->started || p->done || n>p->options.count-p->committed_n || !tokens(p,v,n))return fail(e,"Invalid original committed token cohort");
    if(n)memcpy(p->committed+p->committed_n,v,(size_t)n*4);
    p->committed_n+=n;return LIE_OK;
}
lie_status lie_stream_propose(lie_stream *p,const int32_t *v,uint32_t n,lie_error *e) {
    TRY(owner(p,e));if(!p->started || p->done || n>p->options.depth || !tokens(p,v,n))return fail(e,"Invalid original draft proposal");
    if(n)memcpy(p->proposals,v,(size_t)n*4);
    p->proposal_n=n;return LIE_OK;
}
static lie_status view(lie_stream *p,const int32_t **out,uint32_t *count,const int32_t *v,uint32_t n,lie_error *e) {
    TRY(owner(p,e));if(!external(p,out,sizeof(*out),_Alignof(int32_t *)) || !external(p,count,4,4) || overlap(out,sizeof(*out),count,4))return fail(e,"Invalid original stream view result");
    *out=v;*count=n;return LIE_OK;
}
lie_status lie_stream_window(lie_stream *p,const int32_t **out,uint32_t *count,lie_error *e) {
    TRY(owner(p,e));if(!p->started || p->done || !p->out_n)return fail(e,"Original stream has no pending token");
    /* Validate destination before rewriting its borrowed window buffer. */
    if(!external(p,out,sizeof(*out),_Alignof(int32_t *)) || !external(p,count,4,4) || overlap(out,sizeof(*out),count,4))return fail(e,"Invalid original window result");
    p->window[0]=p->out[p->out_n-1];uint32_t n=p->options.draft?p->proposal_n:0;
    if(n)memcpy(p->window+1,p->proposals,(size_t)n*4);
    *out=p->window;*count=n+1;return LIE_OK;
}
lie_status lie_stream_outputs(lie_stream *p,const int32_t **out,uint32_t *count,lie_error *e) {TRY(owner(p,e));return view(p,out,count,p->out,p->out_n,e);}
lie_status lie_stream_context(lie_stream *p,const int32_t **out,uint32_t *count,lie_error *e) {TRY(owner(p,e));return view(p,out,count,p->context,p->context_n,e);}
lie_status lie_stream_committed(lie_stream *p,const int32_t **out,uint32_t *count,lie_error *e) {TRY(owner(p,e));return view(p,out,count,p->committed,p->committed_n,e);}
lie_status lie_stream_snapshot(lie_stream *p,lie_stream_status *out,lie_error *e) {
    TRY(owner(p,e));if(!external(p,out,sizeof(*out),_Alignof(lie_stream_status)))return fail(e,"Invalid original stream status result");
    lie_stream_stats stats=p->own;stats.decode_ns=p->finished_ns>p->started_ns?p->finished_ns-p->started_ns:0;
    if(p->has_carry){
        if(stats.rounds>UINT64_MAX-p->carry.rounds || stats.drafted>UINT64_MAX-p->carry.drafted || stats.accepted>UINT64_MAX-p->carry.accepted ||
           stats.prefill_ns>UINT64_MAX-p->carry.prefill_ns || stats.decode_ns>UINT64_MAX-p->carry.decode_ns)
            return fail(e,"Original continued statistics exceed bounded counters");
        stats.rounds+=p->carry.rounds;stats.drafted+=p->carry.drafted;stats.accepted+=p->carry.accepted;
        stats.prefill_ns+=p->carry.prefill_ns;stats.decode_ns+=p->carry.decode_ns;stats.cached=p->carry.cached;
        if(p->carry.min_rows && (!stats.min_rows || p->carry.min_rows<stats.min_rows))stats.min_rows=p->carry.min_rows;}
    *out=(lie_stream_status){p->options.prompt_rows,p->options.count,p->options.depth,p->options.vocabulary,p->options.draft,p->options.stop_eos,
        p->out_n,p->context_n,p->committed_n,p->proposal_n,p->owed_n-p->owed_at,p->started,p->done,p->error,stats};return LIE_OK;
}
lie_status lie_stream_prefill(lie_stream *p,double spent,uint32_t cached,lie_error *e) {
    TRY(owner(p,e));
    if(p->started || p->done || !isfinite(spent) || spent<0 || cached>=p->options.prompt_rows ||
       (p->prefill_accounted && cached!=p->own.cached))return fail(e,"Invalid original prompt timing/cache accounting");
    double total=p->prefill_s+spent,ns=total*1e9;
    if(!isfinite(ns) || ns>=0x1p64)return fail(e,"Original prompt timing exceeds bounded nanoseconds");
    p->prefill_s=total;p->own.prefill_ns=(uint64_t)ns;p->own.cached=cached;p->prefill_accounted=1;return LIE_OK;
}
/* For bounded ns durations, numerator fits U64 and its rounded decimal
 * integer fits binary64 exactly. Multiplying the significand by 625 and
 * shifting by 2^4 computes x*10000 as an exact rational. A floating multiply
 * could manufacture a half tie which CPython round(x,4) never saw. */
static double decimal4(double value) {
    uint64_t bits;memcpy(&bits,&value,8);
    uint32_t exponent=(uint32_t)(bits>>52)&2047u;
    if(!exponent)return 0;
    uint64_t numerator=((bits&UINT64_C(0xfffffffffffff))|UINT64_C(0x10000000000000))*625u;
    uint32_t shift=1071u-exponent;
    if(shift>63)return 0;
    uint64_t q=numerator>>shift,rest=numerator&((UINT64_C(1)<<shift)-1),half=UINT64_C(1)<<(shift-1);
    if(rest>half || (rest==half && (q&1)))++q;
    return (double)q/10000.;
}
lie_status lie_stream_stats_original(lie_stream *p,lie_stream_original_stats *out,lie_error *e) {
    TRY(owner(p,e));if(!external(p,out,sizeof(*out),_Alignof(lie_stream_original_stats)))return fail(e,"Invalid original rounded statistics result");
    lie_stream_status raw;TRY(lie_stream_snapshot(p,&raw,e));
    double decode=p->finished_ns>p->started_ns?(double)p->finished_ns/1e9-(double)p->started_ns/1e9:0;
    lie_stream_original_stats own={decimal4(p->prefill_s),decimal4(decode),raw.stats.rounds,raw.stats.drafted,raw.stats.accepted,
        p->options.draft,raw.stats.cached,raw.stats.min_rows};
    if(p->has_carry){own.prefill_s=decimal4(p->original_carry.prefill_s+own.prefill_s);own.decode_s=decimal4(p->original_carry.decode_s+own.decode_s);}
    *out=own;return LIE_OK;
}
lie_status lie_stream_fail(lie_stream *p,lie_error *e) {TRY(owner(p,e));p->error=p->done=1;return LIE_OK;}
lie_status lie_stream_continued(lie_stream *p,size_t budget,lie_stream **out,lie_error *e) {
    TRY(owner(p,e));if(!external(p,out,sizeof(*out),_Alignof(lie_stream *)) || *out || (uint64_t)p->out_n+p->owed_n-p->owed_at>p->options.count)return fail(e,"Invalid original replay admission");
    lie_stream_status status;TRY(lie_stream_snapshot(p,&status,e));lie_stream_original_stats original;TRY(lie_stream_stats_original(p,&original,e));
    lie_stream_options o=p->options;o.metadata_budget_bytes=budget;
    TRY(lie_stream_create(&o,out,e));lie_stream *q=*out;q->carry=status.stats;q->original_carry=original;q->has_carry=1;
    q->owed_n=p->out_n+(p->owed_n-p->owed_at);memcpy(q->owed,p->out,(size_t)p->out_n*4);
    if(p->owed_n>p->owed_at)memcpy(q->owed+p->out_n,p->owed+p->owed_at,(size_t)(p->owed_n-p->owed_at)*4);
    return LIE_OK;
}
lie_status lie_stream_hold(lie_stream *p,lie_error *e) {TRY(owner(p,e));if(p->held)return fail(e,"Original stream is already retained");p->held=1;return LIE_OK;}
lie_status lie_stream_release(lie_stream *p,lie_error *e) {TRY(owner(p,e));if(!p->held)return fail(e,"Original stream is not retained");p->held=0;return LIE_OK;}
lie_status lie_stream_close(lie_stream **out,lie_error *e) {
    if(!out)return fail(e,"Missing original stream close result");
    lie_stream *p=*out;if(!p)return LIE_OK;TRY(owner(p,e));if(p->held)return fail(e,"Original request stream is still retained");
    lie_copy_index_close(&p->copies);free(p);*out=NULL;return LIE_OK;
}
