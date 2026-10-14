/* SPDX-License-Identifier: MIT */
/* Original TensorFold17c73e18 cuda.sampling._draw metadata consumer.
 * TensorFold's MIT notice remains in third_party/TensorFold-LICENSE. */
#include "lie/nucleus.h"
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct {double value;int64_t id,mass;} candidate;
struct lie_nucleus {
    lie_nucleus_options options;
    size_t count,bytes;
    candidate *ordered,*scratch;
    lie_nucleus_pick *pending;
};
typedef struct {uintptr_t first;size_t bytes;} loan;
static lie_status fail(lie_error *e,lie_status s,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return s;
}
static int span(const void *p,uint64_t n,size_t alignment,loan *out) {
    uintptr_t at=(uintptr_t)p;
    if(n>SIZE_MAX || !p || at%alignment || n>UINTPTR_MAX-at)return 0;
    *out=(loan){at,(size_t)n};return 1;
}
static int overlap(loan a,loan b) {
    return a.bytes && b.bytes && (a.first<=b.first?b.first-a.first<a.bytes:a.first-b.first<b.bytes);
}
lie_status lie_nucleus_need(double p,uint64_t total,uint64_t *out,lie_error *e) {
    if(sizeof(double)!=8 || DBL_MANT_DIG!=53 || FLT_RADIX!=2 || DBL_MAX_EXP!=1024)
        return fail(e,LIE_UNSUPPORTED,"Original nucleus requires IEEE binary64");
    if(!out || (uintptr_t)out%_Alignof(uint64_t) || !isfinite(p) || p<=0 || p>=1 || !total || total>INT64_MAX)
        return fail(e,LIE_INVALID,"Invalid exact nucleus cutoff");
    if(fegetround()!=FE_TONEAREST)return fail(e,LIE_UNSUPPORTED,"Nucleus cutoff requires round-to-nearest arithmetic");
    int exponent;double fraction=frexp(p,&exponent);
    uint64_t mantissa=(uint64_t)ldexp(fraction,53),a0=(uint32_t)mantissa,a1=mantissa>>32,b0=(uint32_t)total,b1=total>>32;
    uint64_t low=a0*b0,cross0=a1*b0,cross1=a0*b1,high=a1*b1;
    uint64_t middle=(low>>32)+(uint32_t)cross0+(uint32_t)cross1;
    low=(middle<<32)|(uint32_t)low;high+=(cross0>>32)+(cross1>>32)+(middle>>32);
    unsigned shift=(unsigned)(53-exponent);uint64_t need;int remainder;
    if(shift>=128) {need=0;remainder=high || low;}
    else if(shift>=64) {unsigned bits=shift-64;need=high>>bits;remainder=low || (bits && (high&((UINT64_C(1)<<bits)-1)));}
    else {need=(low>>shift)|(high<<(64-shift));remainder=(low&((UINT64_C(1)<<shift)-1))!=0;}
    *out=need+(uint64_t)remainder;return LIE_OK;
}
lie_status lie_nucleus_plan(const lie_nucleus_options *o,size_t *out,lie_error *e) {
    if(!o || !out || o->abi_version!=1 || o->struct_bytes!=sizeof(*o) || !o->max_rows || o->max_rows>65535 ||
       !o->max_world || o->max_world>LIE_NUCLEUS_MAX_WORLD || !o->max_candidates || o->max_candidates>INT32_MAX ||
       !o->physical_vocabulary || o->physical_vocabulary>INT32_MAX)
        return fail(e,LIE_INVALID,"Invalid original nucleus admission");
    if(sizeof(double)!=8 || DBL_MANT_DIG!=53 || FLT_RADIX!=2 || DBL_MAX_EXP!=1024)
        return fail(e,LIE_UNSUPPORTED,"Original nucleus requires IEEE binary64");
    uint64_t count=(uint64_t)o->max_world*o->max_candidates;
    uint64_t fixed=sizeof(lie_nucleus)+(uint64_t)o->max_rows*sizeof(lie_nucleus_pick);
    if(count>(SIZE_MAX-fixed)/(2*sizeof(candidate)))return fail(e,LIE_RESOURCE_LIMIT,"Nucleus metadata size overflows");
    size_t bytes=(size_t)fixed+(size_t)count*2*sizeof(candidate);
    if(bytes>o->metadata_budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Nucleus metadata exceeds budget");
    *out=bytes;return LIE_OK;
}
lie_status lie_nucleus_create(const lie_nucleus_options *o,lie_nucleus **out,lie_error *e) {
    if(!out || *out)return fail(e,LIE_INVALID,"Invalid nucleus destination");
    size_t bytes;lie_status r=lie_nucleus_plan(o,&bytes,e);if(r!=LIE_OK)return r;
    lie_nucleus *s=calloc(1,bytes);if(!s)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original nucleus storage");
    s->options=*o;s->count=(size_t)o->max_world*o->max_candidates;s->bytes=bytes;
    s->ordered=(candidate *)(s+1);s->scratch=s->ordered+s->count;
    s->pending=(lie_nucleus_pick *)(s->scratch+s->count);*out=s;return LIE_OK;
}
static int earlier(candidate a,candidate b) {
    return a.value>b.value || (a.value==b.value && a.id<=b.id);
}
static void sort(candidate *items,candidate *work,size_t n) {
    for(size_t width=1;width<n;width*=2) {
        for(size_t start=0;start<n;start+=2*width) {
            size_t middle=start+width<n?start+width:n,end=middle+width<n?middle+width:n;
            size_t left=start,right=middle,at=start;
            while(left<middle && right<end)work[at++]=earlier(items[left],items[right])?items[left++]:items[right++];
            while(left<middle)work[at++]=items[left++];
            while(right<end)work[at++]=items[right++];
        }
        memcpy(items,work,n*sizeof(*items));
    }
}
static lie_status plane(const void *p,uint64_t row,uint64_t rank,uint32_t rows,uint32_t world,uint32_t columns,size_t align,loan *out,lie_error *e) {
    if(row<columns || (rows>1 && row>(UINT64_MAX-columns)/(rows-1)))return fail(e,LIE_INVALID,"Invalid nucleus tensor strides");
    uint64_t tail=(uint64_t)(rows-1)*row+columns;
    if(rank<tail)return fail(e,LIE_INVALID,"Invalid nucleus rank stride");
    if(world>1 && rank>(UINT64_MAX-tail)/(world-1))return fail(e,LIE_INVALID,"Nucleus tensor span overflows");
    uint64_t words=(uint64_t)(world-1)*rank+tail;
    if(words>UINT64_MAX/8 || !span(p,words*8,align,out))return fail(e,LIE_INVALID,"Invalid nucleus tensor loan");
    return LIE_OK;
}
static lie_status validate(lie_nucleus *s,const lie_nucleus_args *a,lie_nucleus_pick *out,uint32_t *ready,lie_error *e) {
    if(!s || !a || (uintptr_t)a%_Alignof(lie_nucleus_args) || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->rows || a->rows>s->options.max_rows ||
       !a->world || a->world>s->options.max_world || !a->count || a->count>s->options.max_candidates ||
       !isfinite(a->sampling.temperature) || a->sampling.temperature<=0 || a->sampling.top_k ||
       !isfinite(a->sampling.top_p) || a->sampling.top_p<0 || a->sampling.top_p>1 || !isfinite(a->min_p) || a->min_p<0)
        return fail(e,LIE_INVALID,"Invalid original nucleus draw");
    if(fegetround()!=FE_TONEAREST)return fail(e,LIE_UNSUPPORTED,"Original nucleus requires round-to-nearest arithmetic");
    loan regions[9];
    lie_status r=plane(a->values,a->value_row_stride,a->value_rank_stride,a->rows,a->world,a->count,_Alignof(double),regions,e);if(r!=LIE_OK)return r;
    const int64_t *integers[4]={a->ids,a->mass,a->sums,a->widths};
    for(unsigned i=0;i<4;++i) {r=plane(integers[i],a->integer_row_stride,a->integer_rank_stride,a->rows,a->world,i<2?a->count:1,_Alignof(int64_t),regions+1+i,e);if(r!=LIE_OK)return r;}
    if(!span(a->positions,(uint64_t)a->rows*8,_Alignof(uint64_t),regions+5) ||
       !span(a,sizeof(*a),_Alignof(lie_nucleus_args),regions+6) ||
       !span(out,(uint64_t)a->rows*sizeof(*out),_Alignof(lie_nucleus_pick),regions+7) ||
       !span(ready,sizeof(*ready),_Alignof(uint32_t),regions+8))return fail(e,LIE_INVALID,"Invalid nucleus metadata/result loan");
    loan owned={(uintptr_t)s,s->bytes};
    for(unsigned i=0;i<9;++i)if(overlap(regions[i],owned))return fail(e,LIE_INVALID,"Nucleus operand aliases owned storage");
    for(unsigned i=7;i<9;++i)for(unsigned j=0;j<i;++j)if(overlap(regions[i],regions[j]))return fail(e,LIE_INVALID,"Nucleus result aliases another operand");
    return LIE_OK;
}
lie_status lie_nucleus_draw(lie_nucleus *s,const lie_nucleus_args *a,lie_nucleus_pick *out,uint32_t *ready,lie_error *e) {
    lie_status status=validate(s,a,out,ready,e);if(status!=LIE_OK)return status;
    const int cut=a->sampling.top_p>0 && a->sampling.top_p<1;
    const double min_log=a->min_p>0?log(a->min_p):-INFINITY;
    uint32_t fallback=0;
    for(uint32_t row=0;row<a->rows;++row) {
        uint64_t total=0;uint32_t real[LIE_NUCLEUS_MAX_WORLD];double top=-INFINITY;
        for(uint32_t rank=0;rank<a->world;++rank) {
            size_t vi=(size_t)(rank*a->value_rank_stride+row*a->value_row_stride);
            size_t ii=(size_t)(rank*a->integer_rank_stride+row*a->integer_row_stride);
            int64_t shard=a->sums[ii],width=a->widths[ii];uint64_t candidate_sum=0;real[rank]=0;
            if(shard<0 || width<0 || width>s->options.physical_vocabulary || (uint64_t)shard>INT64_MAX-total)
                return fail(e,LIE_BACKEND_FAILED,"Invalid original nucleus shard mass/width");
            total+=(uint64_t)shard;
            for(uint32_t col=0;col<a->count;++col) {
                double value=a->values[vi+col];int64_t id=a->ids[ii+col],mass=a->mass[ii+col];
                if(isnan(value) || value==INFINITY || mass<0 || (uint64_t)mass>(UINT64_C(1)<<40) || id<-1 || id>=s->options.physical_vocabulary ||
                   (id==-1 && (value!=-INFINITY || mass)))return fail(e,LIE_BACKEND_FAILED,"Invalid original nucleus candidate");
                if(value>top)top=value;
                if(id>=0) {
                    if((uint64_t)mass>(uint64_t)shard-candidate_sum)return fail(e,LIE_BACKEND_FAILED,"Nucleus candidate mass exceeds its shard");
                    s->ordered[(size_t)rank*a->count+real[rank]++]=(candidate){value,id,mass};candidate_sum+=(uint64_t)mass;
                }
            }
            if(real[rank]>(uint64_t)width || candidate_sum>(uint64_t)shard || (real[rank]==(uint64_t)width && candidate_sum!=(uint64_t)shard))
                return fail(e,LIE_BACKEND_FAILED,"Nucleus candidates do not match their shard");
        }
        if(!total)return fail(e,LIE_BACKEND_FAILED,"Original nucleus has zero total mass");
        uint64_t need=0;if(cut) {status=lie_nucleus_need(a->sampling.top_p,total,&need,e);if(status!=LIE_OK)return status;}
        const double floor=top+min_log;
        for(uint32_t rank=0;rank<a->world;++rank) {
            size_t ii=(size_t)(rank*a->integer_rank_stride+row*a->integer_row_stride);
            if(real[rank]==(uint64_t)a->widths[ii])continue;
            candidate *values=s->ordered+(size_t)rank*a->count;sort(values,s->scratch,real[rank]);
            int covered=0;
            if(cut) {uint64_t sum=0;for(uint32_t j=0;j<real[rank];++j) {sum+=(uint64_t)values[j].mass;if(sum>=need) {covered=values[j].value>values[real[rank]-1].value;break;}}}
            else if(a->min_p>0)for(uint32_t j=0;j<real[rank];++j)covered|=values[j].value<floor;
            if(!covered)fallback=1;
        }
        /* Validate every later row even when coverage already requests the
         * original all-row fallback; invalid payload must not signal ready0. */
        if(fallback)continue;
        size_t n=0;
        for(uint32_t rank=0;rank<a->world;++rank) {
            memmove(s->ordered+n,s->ordered+(size_t)rank*a->count,(size_t)real[rank]*sizeof(candidate));n+=real[rank];
        }
        sort(s->ordered,s->scratch,n);size_t kept=n;
        if(cut) {uint64_t sum=0;kept=1;for(size_t j=0;j<n;++j) {sum+=(uint64_t)s->ordered[j].mass;kept+=(sum<need);}}
        if(a->min_p>0) {size_t min_kept=0;for(size_t j=0;j<n;++j)min_kept+=s->ordered[j].value>=floor;if(min_kept<kept)kept=min_kept;}
        if(!kept || kept>n)return fail(e,LIE_BACKEND_FAILED,"Original nucleus selected an empty or uncovered draw");
        size_t best=0;double score=-INFINITY;int found=0;
        for(size_t j=0;j<kept;++j) {
            double value=s->ordered[j].value-log(-log(lie_sampling_uniform_keyed(
                a->sampling.seed,a->positions[row],(uint32_t)s->ordered[j].id)));
            if(!found || (!isnan(score) && (isnan(value) || value>score))) {best=j;score=value;found=1;}
        }
        s->pending[row]=(lie_nucleus_pick){(int32_t)s->ordered[best].id,(double)s->ordered[best].mass/(double)total};
    }
    if(fallback) {*ready=0;return LIE_OK;}
    memcpy(out,s->pending,(size_t)a->rows*sizeof(*out));*ready=1;return LIE_OK;
}
void lie_nucleus_close(lie_nucleus **s) {if(s && *s) {free(*s);*s=NULL;}}
