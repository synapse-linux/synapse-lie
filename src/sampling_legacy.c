/* SPDX-License-Identifier: MIT */
/* Keyed sampling derived from TensorFold engine/exact_sampling.py at
 * 191188075bca56a7c71074a79375eb4c1cb22e1c. Copyright (c) 2026 TensorFold
 * contributors; MIT notice: third_party/TensorFold-LICENSE. Bounded C17
 * ownership, full-vocabulary heap selection and validation are LIE-owned.
 * The separately attributed pairwise reducer retains its BSD-3-Clause notice. */
#include "lie/sampling.h"
#include <fenv.h>
#include <float.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "sampling_sum.h"
_Static_assert(sizeof(float)==4 && FLT_RADIX==2 && FLT_MANT_DIG==24 && sizeof(double)==8 && DBL_MANT_DIG==53,"Sampling requires IEEE binary32/binary64");
typedef struct { double value;uint32_t id; } candidate;
struct lie_sampler { lie_sampling options;uint32_t vocab,count;candidate *rows;double *mass; };
static lie_status fail(lie_error *e,lie_status s,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return s; }
static int span(const void *p,size_t n,size_t align) { uintptr_t x=(uintptr_t)p;return x && !(x%align) && n<=UINTPTR_MAX-x; }
static int overlap(const void *p,size_t n,const void *q,size_t m) { uintptr_t x=(uintptr_t)p,y=(uintptr_t)q;return x<y+m && y<x+n; }
lie_status lie_sampler_plan(uint32_t vocab,const lie_sampling *o,size_t *out,lie_error *e) {
    if(!vocab || vocab>INT32_MAX || !o || !out || !isfinite(o->temperature) || !isfinite(o->top_p) || o->top_p<0 || o->top_p>1)return fail(e,LIE_INVALID,"Invalid sampling configuration");
    uint64_t n=o->temperature<=0?0:(!o->top_k || o->top_k>vocab?vocab:o->top_k);
    if(n>(SIZE_MAX-sizeof(lie_sampler))/(sizeof(candidate)+sizeof(double)))return fail(e,LIE_INVALID,"Sampling workspace size overflows");
    *out=sizeof(lie_sampler)+(size_t)n*(sizeof(candidate)+sizeof(double));return LIE_OK;
}
lie_status lie_sampler_create(uint32_t vocab,const lie_sampling *o,size_t budget,lie_sampler **out,lie_error *e) {
    if(!out || *out)return fail(e,LIE_INVALID,"Invalid sampler destination");
    size_t bytes;lie_status r=lie_sampler_plan(vocab,o,&bytes,e);if(r!=LIE_OK)return r;
    if(bytes>budget)return fail(e,LIE_RESOURCE_LIMIT,"Sampling workspace exceeds budget");
    lie_sampler *s=calloc(1,bytes);if(!s)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate sampling workspace");
    s->options=*o;s->vocab=vocab;s->count=(uint32_t)((bytes-sizeof(*s))/(sizeof(candidate)+sizeof(double)));
    s->rows=(candidate*)(s+1);s->mass=(double*)(s->rows+s->count);*out=s;return LIE_OK;
}
void lie_sampler_destroy(lie_sampler **s) { if(s) { free(*s);*s=NULL; } }
static int better(const candidate *a,const candidate *b) { return a->value>b->value || (a->value==b->value && a->id<b->id); }
static void swap(candidate *a,candidate *b) { double value=a->value;uint32_t id=a->id;a->value=b->value;a->id=b->id;b->value=value;b->id=id; }
static void sift(candidate *a,uint32_t n) {
    uint32_t at=0;
    while(at<n/2) {
        uint32_t child=at*2+1;
        if(child+1<n && better(a+child,a+child+1))++child;
        if(!better(a+at,a+child))break;
        swap(a+at,a+child);at=child;
    }
}
static lie_status choose(lie_sampler *s,const void *data,size_t count,unsigned bf16,uint64_t position,int32_t *out,lie_error *e) {
    size_t unit=bf16?sizeof(uint16_t):sizeof(float);
    if(!s || count!=s->vocab || count>SIZE_MAX/unit || !span(data,count*unit,unit) || !span(out,sizeof(*out),_Alignof(int32_t)) || overlap(data,count*unit,out,sizeof(*out)))return fail(e,LIE_INVALID,"Invalid sampling row or token destination");
    if(fegetround()!=FE_TONEAREST)return fail(e,LIE_UNSUPPORTED,"Sampling requires round-to-nearest arithmetic");
    uint32_t n=0;candidate best={-INFINITY,0};
    for(uint32_t id=0;id<s->vocab;++id) {
        float v;
        if(bf16) { uint32_t bits=(uint32_t)((const uint16_t*)data)[id]<<16;memcpy(&v,&bits,4); }
        else v=((const float*)data)[id];
        if(isnan(v) || v==INFINITY)return fail(e,LIE_BACKEND_FAILED,"Sampling logits contain NaN or positive infinity");
        if(v==-INFINITY)continue;
        candidate c={(double)v,id};
        if(!s->count) { if(better(&c,&best))best=c;continue; }
        if(n<s->count) {
            uint32_t at=n++;s->rows[at]=c;
            while(at && better(s->rows+(at-1)/2,s->rows+at)) { swap(s->rows+(at-1)/2,s->rows+at);at=(at-1)/2; }
        } else if(better(&c,s->rows)) { s->rows[0]=c;sift(s->rows,n); }
    }
    if(!s->count) { if(best.value==-INFINITY)return fail(e,LIE_BACKEND_FAILED,"Sampling row has no eligible token");*out=(int32_t)best.id;return LIE_OK; }
    if(!n)return fail(e,LIE_BACKEND_FAILED,"Sampling row has no eligible token");
    for(uint32_t k=n;k>1;--k) { swap(s->rows,s->rows+k-1);sift(s->rows,k-1); }
    double temperature=fmax(s->options.temperature,1e-6);
    for(uint32_t i=0;i<n;++i)s->rows[i].value/=temperature;
    uint32_t keep=n;
    if(s->options.top_p>0 && s->options.top_p<1) {
        for(uint32_t i=0;i<n;++i)s->mass[i]=exp(s->rows[i].value-s->rows[0].value);
        double total=sampling_sum(s->mass,n),cumulative=0;
        for(uint32_t i=0;i<n;++i) { cumulative+=s->mass[i]/total;if(cumulative>=s->options.top_p) { keep=i+1;break; } }
    }
    double maximum=-INFINITY;uint32_t token=s->rows[0].id;
    for(uint32_t i=0;i<keep;++i) {
        double u=lie_sampling_uniform_keyed(s->options.seed,position,s->rows[i].id);
        double score=u==1?INFINITY:s->rows[i].value-log(-log(u));
        if(score>maximum) { maximum=score;token=s->rows[i].id; }
    }
    *out=(int32_t)token;return LIE_OK;
}
lie_status lie_sampler_bf16(lie_sampler *s,const uint16_t *v,size_t n,uint64_t p,int32_t *out,lie_error *e) { return choose(s,v,n,1,p,out,e); }
lie_status lie_sampler_f32(lie_sampler *s,const float *v,size_t n,uint64_t p,int32_t *out,lie_error *e) { return choose(s,v,n,0,p,out,e); }
