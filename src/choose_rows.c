/* SPDX-License-Identifier: MIT */
/* Frozen TensorFold17c73e18 exact_sampling.choose_rows HOST operation order.
 * TensorFold MIT notice: third_party/TensorFold-LICENSE. NumPy sort/reduction
 * ports are separately BSD-3-Clause with their retained original notices. */
#include "lie/choose_rows.h"
#include <errno.h>
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sampling_sum.h"
#include "sampling_timsort_pinned.h"
struct lie_choose_rows {
    lie_choose_rows_options options;
    size_t bytes;
    float *negative;
    int64_t *ids;
    intptr_t *order,*scratch;
    double *scaled,*score,*mass;
    int32_t *pending;
};
typedef struct {uintptr_t at;uint64_t bytes;} region;
static lie_status fail(lie_error *e,lie_status r,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return r;
}
static uint64_t aligned(uint64_t n) {return (n+7)&~UINT64_C(7);}
static uint64_t keyed_mix(uint64_t n) {
    n=(n^(n>>30))*UINT64_C(0xbf58476d1ce4e5b9);
    n=(n^(n>>27))*UINT64_C(0x94d049bb133111eb);
    return n^(n>>31);
}
static int span(const void *p,uint64_t n,size_t alignment,region *out) {
    uintptr_t at=(uintptr_t)p;
    if(n && (!at || at%alignment || n>SIZE_MAX || n>UINTPTR_MAX-at))return 0;
    *out=(region){at,n};return 1;
}
static int overlap(region a,region b) {
    return a.bytes && b.bytes && (a.at<=b.at?b.at-a.at<a.bytes:a.at-b.at<b.bytes);
}
lie_status lie_choose_rows_plan(const lie_choose_rows_options *o,size_t *out,lie_error *e) {
    if(!o || !out || o->abi_version!=1 || o->struct_bytes!=sizeof(*o) || !o->max_rows || o->max_rows>65535 ||
       !o->max_candidates || o->max_candidates>INT32_MAX || !o->physical_vocabulary || o->physical_vocabulary>INT32_MAX ||
       o->max_candidates>o->physical_vocabulary)
        return fail(e,LIE_INVALID,"Invalid original choose_rows admission");
    if(sizeof(float)!=4 || FLT_RADIX!=2 || FLT_MANT_DIG!=24 || sizeof(double)!=8 || DBL_MANT_DIG!=53 || sizeof(intptr_t)!=8)
        return fail(e,LIE_UNSUPPORTED,"Original choose_rows requires IEEE F32/F64 and 64-bit indices");
    uint64_t n=aligned(sizeof(lie_choose_rows))+aligned((uint64_t)o->max_candidates*4)+
        (uint64_t)o->max_candidates*(8+2*sizeof(intptr_t)+3*8)+(uint64_t)o->max_rows*4;
    if(n>SIZE_MAX || n>o->metadata_budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Original choose_rows exceeds metadata budget");
    *out=(size_t)n;return LIE_OK;
}
lie_status lie_choose_rows_create(const lie_choose_rows_options *o,lie_choose_rows **out,lie_error *e) {
    if(!out || *out)return fail(e,LIE_INVALID,"Invalid original choose_rows destination");
    size_t bytes;lie_status r=lie_choose_rows_plan(o,&bytes,e);if(r!=LIE_OK)return r;
    lie_choose_rows *p=calloc(1,bytes);if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original choose_rows storage");
    p->options=*o;p->bytes=bytes;char *at=(char *)p+aligned(sizeof(*p));uint32_t n=o->max_candidates;
    p->negative=(float *)at;at+=aligned((uint64_t)n*4);
    p->ids=(int64_t *)at;at+=(uint64_t)n*8;
    p->order=(intptr_t *)at;at+=(uint64_t)n*sizeof(intptr_t);
    p->scratch=(intptr_t *)at;at+=(uint64_t)n*sizeof(intptr_t);
    p->scaled=(double *)at;at+=(uint64_t)n*8;
    p->score=(double *)at;at+=(uint64_t)n*8;
    p->mass=(double *)at;at+=(uint64_t)n*8;p->pending=(int32_t *)at;
    *out=p;return LIE_OK;
}
static lie_status validate(lie_choose_rows *p,const lie_choose_rows_args *a,int32_t *out,lie_error *e) {
    if(!p || !a || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || a->rows>p->options.max_rows ||
       !a->candidates || a->candidates>p->options.max_candidates || !isfinite(a->sampling.temperature) || a->sampling.temperature<=0 ||
       !isfinite(a->sampling.top_p) || a->sampling.top_p<0 || a->sampling.top_p>1 || !isfinite(a->min_p) || a->min_p<0 ||
       a->value_row_stride<a->candidates || (a->ids && a->id_row_stride && a->id_row_stride<a->candidates))
        return fail(e,LIE_INVALID,"Invalid original choose_rows packet or sampling");
    if(fegetround()!=FE_TONEAREST)return fail(e,LIE_UNSUPPORTED,"Original choose_rows requires round-to-nearest arithmetic");
    region regions[5];uint64_t values=0,ids=0;
    if(a->rows) {
        if(a->rows>1 && (a->value_row_stride>(UINT64_MAX-a->candidates)/(a->rows-1) ||
           a->id_row_stride>(UINT64_MAX-a->candidates)/(a->rows-1)))return fail(e,LIE_INVALID,"Original choose_rows strides overflow");
        values=(uint64_t)(a->rows-1)*a->value_row_stride+a->candidates;
        if(a->ids)ids=(uint64_t)(a->rows-1)*a->id_row_stride+a->candidates;
    }
    if(values>UINT64_MAX/4 || ids>UINT64_MAX/8 || !span(a->values,values*4,_Alignof(float),regions) ||
       !span(a->ids,ids*8,_Alignof(int64_t),regions+1) || !span(a->positions,(uint64_t)a->rows*8,_Alignof(uint64_t),regions+2) ||
       !span(a,sizeof(*a),_Alignof(lie_choose_rows_args),regions+3) ||
       !span(out,(uint64_t)a->rows*4,_Alignof(int32_t),regions+4))return fail(e,LIE_INVALID,"Invalid original choose_rows loans");
    region own={(uintptr_t)p,p->bytes};
    for(uint32_t i=0;i<5;++i)if(overlap(regions[i],own))return fail(e,LIE_INVALID,"Original choose_rows operand aliases owner storage");
    for(uint32_t i=0;i<4;++i)if(overlap(regions[4],regions[i]))return fail(e,LIE_INVALID,"Original choose_rows output aliases input");
    if(a->ids)for(uint32_t row=0;row<a->rows;++row)for(uint32_t col=0;col<a->candidates;++col) {
        int64_t id=a->ids[(uint64_t)row*a->id_row_stride+col];
        if(id<0 || id>=p->options.physical_vocabulary)return fail(e,LIE_INVALID,"Original choose_rows physical ID outside vocabulary");
    }
    return LIE_OK;
}
lie_status lie_choose_rows_draw(lie_choose_rows *p,const lie_choose_rows_args *a,int32_t *out,lie_error *e) {
    lie_status r=validate(p,a,out,e);if(r!=LIE_OK)return r;
    uint32_t k=a->sampling.top_k && a->sampling.top_k<a->candidates?a->sampling.top_k:a->candidates;
    double temperature=fmax(a->sampling.temperature,1e-6),min_log=a->min_p>0?log(a->min_p):-INFINITY;
    /* Original uniform_rows receives np.asarray(Python position sequence).
     * Mixed nonnegative I64/U64 inference promotes the entire sequence to
     * F64 before astype(U64), including its round-to-nearest precision loss.
     * Physical engine positions are below this boundary, but keep the rule. */
    uint32_t signed_positions=0,unsigned_positions=0;
    for(uint32_t row=0;row<a->rows;++row) {
        signed_positions|=a->positions[row]<=INT64_MAX;
        unsigned_positions|=a->positions[row]>INT64_MAX;
    }
    /* Original uniform_rows: seed mix once, then position mix once per row,
     * then physical-ID mix per retained candidate. Never advance RNG state. */
    uint64_t seed_key=keyed_mix(a->sampling.seed+UINT64_C(0x9e3779b97f4a7c15));
    for(uint32_t row=0;row<a->rows;++row) {
        const float *values=a->values+(uint64_t)row*a->value_row_stride;
        for(uint32_t col=0;col<a->candidates;++col) {
            p->ids[col]=a->ids?a->ids[(uint64_t)row*a->id_row_stride+col]:(int64_t)col;
            p->negative[col]=-values[col];p->order[col]=(intptr_t)col;
        }
        /* NumPy lexsort sorts the first key, then stably the second key. */
        if(lie_sort_i64_atimsort_(p->ids,p->order,a->candidates,p->scratch,p->options.max_candidates) ||
           lie_sort_f32_atimsort_(p->negative,p->order,a->candidates,p->scratch,p->options.max_candidates))
            return fail(e,LIE_BACKEND_FAILED,"Original choose_rows stable sort exceeded admitted scratch");
        uint64_t position=a->positions[row];
        if(signed_positions && unsigned_positions) {
            double inferred=(double)position;
            /* The reference NumPy2.5.3 U64 cast saturates this upper edge.
             * Check before conversion to avoid an out-of-range C cast. The
             * installed GPU reference provider remains a separate gate. */
            position=inferred>=0x1p64?UINT64_MAX:(uint64_t)inferred;
        }
        uint64_t row_key=keyed_mix(seed_key^(position*UINT64_C(0xd1b54a32d192ed03)));
        for(uint32_t col=0;col<k;++col) {
            p->scaled[col]=(double)values[p->order[col]]/temperature;
            uint64_t key=keyed_mix(row_key^(uint64_t)p->ids[p->order[col]]);
            double uniform=(double)(key>>11)*0x1p-53+0x1p-54;
            p->score[col]=p->scaled[col]-log(-log(uniform));
        }
        if(a->sampling.top_p>0 && a->sampling.top_p<1) {
            double top=p->scaled[0];
            for(uint32_t col=1;col<k;++col)if(p->scaled[col]>top || isnan(p->scaled[col]))top=p->scaled[col];
            for(uint32_t col=0;col<k;++col)p->mass[col]=exp(p->scaled[col]-top);
            double total=sampling_sum(p->mass,k),cumulative=0;uint32_t keep=1;
            for(uint32_t col=0;col<k;++col) {p->mass[col]/=total;cumulative+=p->mass[col];keep+=(cumulative<a->sampling.top_p);}
            for(uint32_t col=keep;col<k;++col)p->score[col]=-INFINITY;
        }
        if(a->min_p>0) {
            double floor=p->scaled[0]+min_log;
            for(uint32_t col=0;col<k;++col)if(p->scaled[col]<floor)p->score[col]=-INFINITY;
        }
        uint32_t best=0;
        for(uint32_t col=1;col<k && !isnan(p->score[best]);++col)
            if(p->score[col]>p->score[best] || isnan(p->score[col]))best=col;
        p->pending[row]=(int32_t)p->ids[p->order[best]];
    }
    if(a->rows)memcpy(out,p->pending,(size_t)a->rows*4);
    return LIE_OK;
}
void lie_choose_rows_close(lie_choose_rows **out) {if(out){free(*out);*out=NULL;}}
