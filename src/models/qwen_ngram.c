/* SPDX-License-Identifier: MIT */
/* Derived indexing from TensorFold qwen4_exp/cuda/ngram.py at
 * 191188075bca56a7c71074a79375eb4c1cb22e1c. Copyright (c) 2026 TensorFold
 * contributors; retained MIT notice in third_party/TensorFold-LICENSE.
 * Bounded immutable C ownership, validation and prefix materialization: LIE. */
#include "lie/qwen_ngram.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
struct lie_qwen_ngram { lie_qwen_ngram_info info; };
/* First-party resource policy; independent of the indexing algorithm above. */
lie_row_io lie_qwen_ngram_reader_io(lie_weight_encoding encoding,uint32_t elements,
    lie_row_io requested,const char *architecture) {
    /* Qualified encoded rows are smaller than the aligned direct-read span.
     * Do not transfer this measured choice to other formats/devices by guess. */
    if (requested == LIE_ROW_DIRECT_AUTO && encoding == LIE_WEIGHT_ENCODING_BF16 &&
        elements == 160 && architecture && !strncmp(architecture, "gfx1151", 7) &&
        (architecture[7] == '\0' || architecture[7] == ':'))
        return LIE_ROW_BUFFERED;
    return requested;
}

size_t lie_qwen_ngram_cache_budget(lie_weight_encoding encoding,uint32_t elements,
    size_t requested_bytes,bool expanded_candidate) {
    const size_t default_bytes = (size_t)8 * 1024 * 1024;
    if (expanded_candidate && encoding == LIE_WEIGHT_ENCODING_BF16 &&
        elements == 160 && requested_bytes == default_bytes)
        return (size_t)32 * 1024 * 1024;
    return requested_bytes;
}
static lie_status fail(lie_error *e,lie_status s,const char *m) { if(e)snprintf(e->message,sizeof(e->message),"%s",m);return s; }
static uint64_t mix(uint64_t x) {
    x+=UINT64_C(0x9e3779b97f4a7c15);x=(x^(x>>30))*UINT64_C(0xbf58476d1ce4e5b9);x=(x^(x>>27))*UINT64_C(0x94d049bb133111eb);return x^(x>>31);
}
static int prime(uint64_t v) {
    if(v<2)return 0;
    if(!(v%2))return v==2;
    for(uint64_t d=3;d<=v/d;d+=2)if(v%d==0)return 0;
    return 1;
}
lie_status lie_qwen_ngram_create(const lie_qwen_mlx_config *c,uint32_t ordinal,lie_qwen_ngram **out,lie_error *e) {
    if(!c || !out || *out || !c->ple_count || c->ple_count>LIE_QWEN_MLX_PLE_LAYERS || ordinal>=c->ple_count ||
       !c->vocab || c->vocab>1048576 || c->ple_eos>=c->vocab || c->ngram_size<2 || c->ngram_size>LIE_QWEN_NGRAM_MAX ||
       !c->ngram_heads || c->ngram_heads>64 || !c->ngram_vocab_base || !c->ngram_divisor || c->ngram_divisor>65536 ||
       !c->ple_dim || c->ple_dim>65536) return fail(e,LIE_INVALID,"Invalid Qwen n-gram configuration or handle");
    unsigned heads=(c->ngram_size-1)*c->ngram_heads;
    if(c->ple_dim%heads || (c->ple_dim/heads)%32 || c->ple_dim/heads>256) return fail(e,LIE_INVALID,"Unsupported n-gram head dimensions");
    lie_qwen_ngram *p=calloc(1,sizeof(*p));if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate n-gram plan");
    lie_qwen_ngram_info *i=&p->info;
    i->vocab=c->vocab;i->eos=c->ple_eos;i->n=c->ngram_size;i->heads=heads;i->heads_per_ngram=c->ngram_heads;i->head_dim=c->ple_dim/heads;
    uint64_t half=(INT64_MAX/(uint64_t)c->vocab)/2,base=(uint64_t)c->ngram_seed+10007u*ordinal;
    if(!half)half=1;
    for(unsigned n=0;n<i->n;++n)i->multipliers[n]=2*(mix(base+UINT64_C(0x9e3779b97f4a7c15)*(n+1))%half)+1;
    uint64_t next=(uint64_t)c->ngram_vocab_base-1,total=0;
    for(unsigned h=0;h<(ordinal+1)*heads;++h) {
        do { ++next;if(next>UINT32_MAX) { free(p);return fail(e,LIE_UNSUPPORTED,"N-gram prime exceeds the supported head range"); } } while(!prime(next));
        if(h>=ordinal*heads) { unsigned j=h-ordinal*heads;i->sizes[j]=next;i->offsets[j]=total;total+=next; }
    }
    i->rows=((total+c->ngram_divisor-1)/c->ngram_divisor)*c->ngram_divisor;*out=p;return LIE_OK;
}
void lie_qwen_ngram_destroy(lie_qwen_ngram **p) { if(p) { free(*p);*p=NULL; } }
lie_status lie_qwen_ngram_get_info(const lie_qwen_ngram *p,lie_qwen_ngram_info *out,lie_error *e) {
    if(!p || !out)return fail(e,LIE_INVALID,"Invalid n-gram information request");
    *out=p->info;return LIE_OK;
}
static int span(const void *p,size_t n,unsigned alignment) { uintptr_t x=(uintptr_t)p;return x && !(x%alignment) && n<=UINTPTR_MAX-x; }
static int overlap(const void *p,size_t n,const void *q,size_t m) { uintptr_t x=(uintptr_t)p,y=(uintptr_t)q;return n && m && x<y+m && y<x+n; }
static lie_status inputs(const lie_qwen_ngram *p,const int32_t *history,const int32_t *tokens,uint32_t rows,lie_error *e) {
    if(!p || rows>65535 || !span(history,(p->info.n-1)*4,4) || (rows && !span(tokens,(size_t)rows*4,4)))return fail(e,LIE_INVALID,"Invalid n-gram token spans");
    for(unsigned n=0;n<p->info.n-1;++n)if(history[n]<0 || (uint32_t)history[n]>=p->info.vocab)return fail(e,LIE_INVALID,"Invalid n-gram history token");
    for(unsigned n=0;n<rows;++n)if(tokens[n]<0 || (uint32_t)tokens[n]>=p->info.vocab)return fail(e,LIE_INVALID,"Invalid n-gram input token");
    return LIE_OK;
}
lie_status lie_qwen_ngram_ids(const lie_qwen_ngram *p,const int32_t *history,const int32_t *tokens,uint32_t rows,uint64_t *out,size_t capacity,lie_error *e) {
    lie_status s=inputs(p,history,tokens,rows,e);if(s!=LIE_OK)return s;
    if(!rows)return fail(e,LIE_INVALID,"N-gram indexing requires a nonempty window");
    size_t count=(size_t)rows*p->info.heads,bytes=count*8;
    if(capacity<count)return fail(e,LIE_BUFFER_SMALL,"N-gram row ID destination is too small");
    if(!span(out,bytes,8) || overlap(out,bytes,p,sizeof(*p)) || overlap(out,bytes,history,(p->info.n-1)*4) || overlap(out,bytes,tokens,(size_t)rows*4))
        return fail(e,LIE_INVALID,"Invalid or overlapping n-gram row ID destination");
    int32_t hist[LIE_QWEN_NGRAM_MAX-1];memcpy(hist,history,(p->info.n-1)*4);const lie_qwen_ngram_info *i=&p->info;
    for(unsigned row=0;row<rows;++row) {
        uint64_t mixed=(uint64_t)(uint32_t)tokens[row]*i->multipliers[0];unsigned reset=0;
        for(unsigned lag=1;lag<i->n;++lag) {
            uint32_t token=reset?i->eos:(uint32_t)hist[i->n-1-lag];reset|=token==i->eos;
            mixed^=(uint64_t)token*i->multipliers[lag];unsigned start=(lag-1)*i->heads_per_ngram;
            for(unsigned h=start;h<start+i->heads_per_ngram;++h)out[(size_t)row*i->heads+h]=mixed%i->sizes[h]+i->offsets[h];
        }
        memmove(hist,hist+1,(i->n-2)*4);hist[i->n-2]=tokens[row];
    }
    return LIE_OK;
}
lie_status lie_qwen_ngram_history(const lie_qwen_ngram *p,const int32_t *history,const int32_t *tokens,uint32_t keep,int32_t *out,lie_error *e) {
    lie_status s=inputs(p,history,tokens,keep,e);if(s!=LIE_OK)return s;
    size_t n=p->info.n-1,bytes=n*4;
    if(!span(out,bytes,4) || overlap(out,bytes,p,sizeof(*p)))return fail(e,LIE_INVALID,"Invalid n-gram history destination");
    int32_t next[LIE_QWEN_NGRAM_MAX-1];
    for(size_t j=0;j<n;++j) { size_t source=keep+j;next[j]=source<n?history[source]:tokens[source-n]; }
    memcpy(out,next,bytes);return LIE_OK;
}

void lie_qwen_ngram_options_init(lie_qwen_ngram_options *o) {
    if(o)*o=(lie_qwen_ngram_options){
        .abi_version=LIE_QWEN4EXP_NGRAM_OPTIONS_ABI,.struct_bytes=sizeof(*o)
    };
}

bool lie_qwen_ngram_plan(const lie_qwen_ngram_options *o,const int32_t *history,
    size_t history_count,const int32_t *tokens,size_t count,uint32_t *rows,
    size_t capacity,int32_t *tail,size_t tail_capacity) {
    if(!o || o->abi_version!=LIE_QWEN4EXP_NGRAM_OPTIONS_ABI ||
       o->struct_bytes!=sizeof(*o) || o->order<2 ||
       o->order>LIE_QWEN4EXP_NGRAM_ORDER || !o->heads_per_order ||
       o->heads_per_order>LIE_QWEN4EXP_NGRAM_HEADS/(o->order-1) ||
       o->eos_token>INT32_MAX || !history ||
       history_count<o->order-1 || history_count>=LIE_QWEN4EXP_NGRAM_ORDER ||
       !tail || tail_capacity<history_count)
        return false;
    size_t heads=(o->order-1)*o->heads_per_order;
    if(count>SIZE_MAX/heads || capacity<count*heads ||
       (count && (!tokens || !rows)))return false;
    for(size_t h=0;h<heads;++h)
        if(!o->vocab[h] || o->offsets[h]>UINT32_MAX-(o->vocab[h]-1))return false;
    for(size_t i=0;i<count;++i)if(tokens[i]<0)return false;
    int32_t previous[LIE_QWEN4EXP_NGRAM_ORDER-1];
    memcpy(previous,history,history_count*sizeof(*history));
    for(size_t i=0;i<count;++i) {
        uint64_t ctx[LIE_QWEN4EXP_NGRAM_ORDER];ctx[0]=(uint64_t)tokens[i];
        bool cut=false;
        for(size_t j=1;j<o->order;++j) {
            int32_t token=previous[j-1];
            cut|=token<0 || (uint32_t)token==o->eos_token;
            ctx[j]=cut?o->eos_token:(uint64_t)token;
        }
        for(size_t order=2;order<=o->order;++order) {
            uint64_t mixed=ctx[0]*o->multipliers[0];
            for(size_t j=1;j<order;++j)mixed^=ctx[j]*o->multipliers[j];
            size_t base=(order-2)*o->heads_per_order;
            for(size_t g=0;g<o->heads_per_order;++g) {
                size_t h=base+g;
                rows[i*heads+h]=(uint32_t)(mixed%o->vocab[h])+o->offsets[h];
            }
        }
        for(size_t j=history_count;j-->1;)previous[j]=previous[j-1];
        previous[0]=tokens[i];
    }
    memcpy(tail,previous,history_count*sizeof(*tail));
    return true;
}
