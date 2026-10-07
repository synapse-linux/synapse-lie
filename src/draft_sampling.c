/* SPDX-License-Identifier: MIT */
/* Original MultiDecoder._picks HOST consumer at TensorFold17c73e18.
 * TensorFold contributors' MIT notice: third_party/TensorFold-LICENSE. */
#include "lie/draft.h"
#include "lie/choose_rows.h"
#include <fenv.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
struct lie_draft_sampler {
    uint32_t vocabulary,physical_vocabulary,slots,maximum,serial;
    const uint32_t *id_map;
    lie_draft_sampling sampling[LIE_DRAFT_MAX_SLOTS];
    lie_choose_rows *samplers[LIE_DRAFT_MAX_SLOTS];
    int64_t *mapped;
};
static lie_status fail(lie_error *e,lie_status s,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return s;}
static int overlap(const void *a,size_t n,const void *b,size_t m) {uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return x<=y?y-x<n:x-y<m;}
static uint32_t width(uint32_t vocab,const lie_draft_sampling *s,uint32_t serial) {
    if(!s->present || s->options.temperature<=0)return 1;
    if(!s->options.top_k)return serial?vocab:1;
    uint64_t k=(uint64_t)s->options.top_k+8;return k>vocab?vocab:(uint32_t)k;
}
static lie_status plan(const lie_draft_sampler_options *o,size_t *out,uint32_t serial,lie_error *e) {
    if(!o || !out || o->abi_version!=1 || o->struct_bytes!=sizeof(*o) || !o->vocabulary || o->vocabulary>INT32_MAX ||
       !o->physical_vocabulary || o->physical_vocabulary>INT32_MAX || !o->slots || o->slots>LIE_DRAFT_MAX_SLOTS || !o->sampling || (!o->id_map && o->vocabulary!=o->physical_vocabulary))return fail(e,LIE_INVALID,"Invalid draft sampling geometry");
    uint32_t k=1;
    for(uint32_t i=0;i<o->slots;++i) {const lie_draft_sampling *s=o->sampling+i;size_t bytes;
        if(s->present>1 || !isfinite(s->min_p) || s->min_p<0)return fail(e,LIE_INVALID,"Invalid draft sampling configuration");
        if(s->present) {lie_status r=lie_sampler_plan(o->vocabulary,&s->options,&bytes,e);if(r!=LIE_OK)return r;}
        uint32_t w=width(o->vocabulary,s,serial);if(w>k)k=w;
    }
    size_t bytes=sizeof(lie_draft_sampler)+(size_t)k*8;
    for(uint32_t i=0;i<o->slots;++i)if(o->sampling[i].present && o->sampling[i].options.temperature>0) {
        lie_choose_rows_options admission={1,sizeof(admission),1,k,o->physical_vocabulary,SIZE_MAX};
        size_t n;lie_status r=lie_choose_rows_plan(&admission,&n,e);if(r!=LIE_OK)return r;
        if(n>SIZE_MAX-bytes)return fail(e,LIE_RESOURCE_LIMIT,"Draft sampling metadata overflows");
        bytes+=n;
    }
    if(bytes>o->metadata_budget_bytes)return fail(e,LIE_RESOURCE_LIMIT,"Draft sampling metadata exceeds budget");
    *out=bytes;return LIE_OK;
}
lie_status lie_draft_sampler_plan(const lie_draft_sampler_options *o,size_t *out,lie_error *e) {return plan(o,out,0,e);}
lie_status lie_draft_initial_sampler_plan(const lie_draft_sampler_options *o,size_t *out,lie_error *e) {return plan(o,out,1,e);}
static lie_status create(const lie_draft_sampler_options *o,lie_draft_sampler **out,uint32_t serial,lie_error *e) {
    if(!out || *out)return fail(e,LIE_INVALID,"Invalid draft sampler destination");
    size_t bytes;lie_status r=plan(o,&bytes,serial,e);if(r!=LIE_OK)return r;
    if(o->id_map)for(uint32_t i=0;i<o->vocabulary;++i)if(o->id_map[i]>=o->physical_vocabulary)return fail(e,LIE_INVALID,"Draft map token outside physical vocabulary");
    uint32_t k=1;for(uint32_t i=0;i<o->slots;++i) {uint32_t w=width(o->vocabulary,o->sampling+i,serial);if(w>k)k=w;}
    lie_draft_sampler *s=calloc(1,sizeof(*s)+(size_t)k*8);if(!s)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate draft sampling metadata");
    s->vocabulary=o->vocabulary;s->physical_vocabulary=o->physical_vocabulary;s->slots=o->slots;s->maximum=k;s->serial=serial;s->id_map=o->id_map;s->mapped=(int64_t*)(s+1);
    memcpy(s->sampling,o->sampling,(size_t)o->slots*sizeof(*o->sampling));
    for(uint32_t i=0;i<s->slots;++i)if(s->sampling[i].present && s->sampling[i].options.temperature>0) {
        lie_choose_rows_options admission={1,sizeof(admission),1,k,o->physical_vocabulary,SIZE_MAX};
        r=lie_choose_rows_create(&admission,s->samplers+i,e);if(r!=LIE_OK) {lie_draft_sampler_close(&s);return r;}
    }
    *out=s;return LIE_OK;
}
lie_status lie_draft_sampler_create(const lie_draft_sampler_options *o,lie_draft_sampler **out,lie_error *e) {return create(o,out,0,e);}
lie_status lie_draft_initial_sampler_create(const lie_draft_sampler_options *o,lie_draft_sampler **out,lie_error *e) {return create(o,out,1,e);}
lie_status lie_draft_sampler_width(lie_draft_sampler *s,const uint32_t *slots,uint32_t n,uint32_t *out,lie_error *e) {
    if(!s || !slots || !n || n>s->slots || !out || (s->serial && n!=1))return fail(e,LIE_INVALID,"Invalid draft sampling cohort");
    uint32_t k=1,seen=0;
    for(uint32_t i=0;i<n;++i) {if(slots[i]>=s->slots || (seen&(1u<<slots[i])))return fail(e,LIE_INVALID,"Invalid or repeated draft slot");
        seen|=1u<<slots[i];uint32_t w=width(s->vocabulary,s->sampling+slots[i],s->serial);if(w>k)k=w;
    }
    *out=k;return LIE_OK;
}
lie_status lie_draft_sampler_pick(lie_draft_sampler *s,const uint32_t *slots,const uint64_t *positions,const lie_draft_candidates *rows,uint32_t n,lie_draft_pick *out,lie_error *e) {
    uint32_t k;lie_status r=lie_draft_sampler_width(s,slots,n,&k,e);if(r!=LIE_OK)return r;
    if(fegetround()!=FE_TONEAREST)return fail(e,LIE_UNSUPPORTED,"Draft sampling requires round-to-nearest arithmetic");
    if(!positions || !rows || !out || overlap(out,(size_t)n*sizeof(*out),slots,(size_t)n*4) || overlap(out,(size_t)n*sizeof(*out),positions,(size_t)n*8) || overlap(out,(size_t)n*sizeof(*out),rows,(size_t)n*sizeof(*rows)) ||
       (s->id_map && overlap(out,(size_t)n*sizeof(*out),s->id_map,(size_t)s->vocabulary*4)))return fail(e,LIE_INVALID,"Invalid draft sampling result loan");
    for(uint32_t i=0;i<n;++i) {const lie_draft_candidates *a=rows+i;
        if(a->count!=k || !a->values || !a->columns || a->top_column>=s->vocabulary || overlap(out,(size_t)n*sizeof(*out),a->values,(size_t)k*4) || overlap(out,(size_t)n*sizeof(*out),a->columns,(size_t)k*4))return fail(e,LIE_INVALID,"Draft candidate packet differs from original cohort width");
        uint32_t greedy=!s->sampling[slots[i]].present || s->sampling[slots[i]].options.temperature<=0;
        if(a->status || !isfinite(a->logsumexp) || ((!s->serial || greedy) && (!isfinite(a->top) || a->top>a->logsumexp)))return fail(e,LIE_BACKEND_FAILED,"Draft numerical candidate validation failed");
        for(uint32_t j=0;j<k;++j) {
            if(a->columns[j]<0 || (uint32_t)a->columns[j]>=s->vocabulary)return fail(e,LIE_INVALID,"Draft candidate column outside vocabulary");
            if(isnan(a->values[j]) || a->values[j]==INFINITY || a->values[j]>(s->serial && !greedy?a->logsumexp:a->top))return fail(e,LIE_BACKEND_FAILED,"Invalid draft candidate value");
        }
    }
    lie_draft_pick selected[LIE_DRAFT_MAX_SLOTS];
    for(uint32_t i=0;i<n;++i) {const lie_draft_candidates *a=rows+i;const lie_draft_sampling *p=s->sampling+slots[i];float raw=a->top;int32_t token;
        if(!p->present || p->options.temperature<=0)token=(int32_t)(s->id_map?s->id_map[a->top_column]:a->top_column);
        else {
            for(uint32_t j=0;j<k;++j)s->mapped[j]=(int64_t)(s->id_map?s->id_map[a->columns[j]]:(uint32_t)a->columns[j]);
            lie_choose_rows_args draw={.abi_version=1,.struct_bytes=sizeof(draw),.rows=1,.candidates=k,
                .values=a->values,.ids=s->mapped,.value_row_stride=k,.id_row_stride=k,
                .positions=positions+i,.sampling=p->options,.min_p=p->min_p};
            r=lie_choose_rows_draw(s->samplers[slots[i]],&draw,&token,e);if(r!=LIE_OK)return r;
            raw=-INFINITY;for(uint32_t j=0;j<k;++j)if(s->mapped[j]==token) {raw=a->values[j];break;}
        }
        selected[i]=(lie_draft_pick){token,exp((double)raw-(double)a->logsumexp)};
    }
    memcpy(out,selected,(size_t)n*sizeof(*out));return LIE_OK;
}
void lie_draft_sampler_close(lie_draft_sampler **s) {if(s && *s) {for(uint32_t i=0;i<(*s)->slots;++i)lie_choose_rows_close((*s)->samplers+i);free(*s);*s=NULL;}}
