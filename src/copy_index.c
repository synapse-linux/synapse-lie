/* SPDX-License-Identifier: MIT */
/* Control translation of TensorFold17c73e18 CopyIndex. TensorFold contributors'
 * MIT notice is retained in third_party/TensorFold-LICENSE. */
#include "lie/copy_index.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
typedef struct {uint32_t key,latest;} bucket;
struct lie_copy_index {
    lie_copy_index_options options;
    size_t bytes,buckets;
    uint32_t limit,indexed,unique;
    bucket *table;
    uint32_t *previous;
    int32_t *keys,*proposal;
};
static lie_status fail(lie_error *e,lie_status r,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return r;
}
static int overlap(const void *a,size_t n,const void *b,size_t m) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;return n && m && (x<=y?y-x<n:x-y<m);
}
static int external(lie_copy_index *p,const void *v,size_t n,size_t align) {
    uintptr_t x=(uintptr_t)v;
    return (!n || (v && !(x%align) && n<=UINTPTR_MAX-x)) && !overlap(p,p->bytes,v,n);
}
static int add_product(uint64_t *total,uint64_t n,uint64_t width) {
    if(width && n>(UINT64_MAX-*total)/width)return 0;
    *total+=n*width;return 1;
}
static lie_status geometry(const lie_copy_index_options *o,size_t *bytes,size_t *buckets,uint32_t *limit,lie_error *e) {
    if(!o || o->abi_version!=LIE_COPY_INDEX_ABI || o->struct_bytes!=sizeof(*o) || !o->max_context || !o->min_match || !o->max_nodes)
        return fail(e,LIE_INVALID,"Invalid original copy index geometry");
    /* propose never indexes at all if its maximum context is shorter than
     * 2*n; update remains available and therefore still reserves len-n starts. */
    uint32_t entries=o->max_context>o->min_match?o->max_context-o->min_match:0;
    uint64_t slots=1;while(slots<2*(uint64_t)entries)slots*=2;
    uint64_t total=sizeof(lie_copy_index);
    if(!add_product(&total,slots,sizeof(bucket)) || !add_product(&total,entries,4+4*(uint64_t)o->min_match) ||
       !add_product(&total,o->max_nodes,4) || total>SIZE_MAX || total>o->metadata_budget_bytes)
        return fail(e,LIE_RESOURCE_LIMIT,"Original copy index exceeds metadata budget");
    *bytes=(size_t)total;*buckets=(size_t)slots;*limit=entries;return LIE_OK;
}
lie_status lie_copy_index_plan(const lie_copy_index_options *o,size_t *bytes,lie_error *e) {
    if(!bytes)return fail(e,LIE_INVALID,"Missing copy index size result");
    size_t slots;uint32_t limit;return geometry(o,bytes,&slots,&limit,e);
}
lie_status lie_copy_index_create(const lie_copy_index_options *o,lie_copy_index **out,lie_error *e) {
    if(!out || *out)return fail(e,LIE_INVALID,"Invalid copy index destination");
    size_t bytes,slots;uint32_t limit;lie_status r=geometry(o,&bytes,&slots,&limit,e);if(r!=LIE_OK)return r;
    if(overlap(out,sizeof(*out),o,sizeof(*o)))return fail(e,LIE_INVALID,"Copy index destination overlaps its options");
    lie_copy_index *p=calloc(1,bytes);if(!p)return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate original copy index");
    p->options=*o;p->bytes=bytes;p->buckets=slots;p->limit=limit;p->table=(bucket *)(p+1);
    p->previous=(uint32_t *)(p->table+slots);p->keys=(int32_t *)(p->previous+limit);
    p->proposal=p->keys+(size_t)limit*o->min_match;*out=p;return LIE_OK;
}
static size_t find(lie_copy_index *p,const int32_t *gram) {
    uint64_t hash=UINT64_C(14695981039346656037);
    for(uint32_t i=0;i<p->options.min_match;++i){hash^=(uint32_t)gram[i];hash*=UINT64_C(1099511628211);}
    size_t at=(size_t)hash&(p->buckets-1);
    while(p->table[at].key && memcmp(p->keys+(size_t)(p->table[at].key-1)*p->options.min_match,gram,(size_t)p->options.min_match*4))
        at=(at+1)&(p->buckets-1);
    return at;
}
static int context(lie_copy_index *p,const int32_t *v,uint32_t n) {
    return n<=p->options.max_context && (uint64_t)n*4<=SIZE_MAX && external(p,v,(size_t)n*4,_Alignof(int32_t));
}
static void update(lie_copy_index *p,const int32_t *v,uint32_t rows) {
    uint32_t n=p->options.min_match,last=rows>n?rows-n:0;
    for(uint32_t start=p->indexed;start<last;++start) {
        bucket *b=p->table+find(p,v+start);
        if(!b->key){b->key=start+1;memcpy(p->keys+(size_t)start*n,v+start,(size_t)n*4);++p->unique;}
        p->previous[start]=b->latest;b->latest=start+1;
    }
    if(last>p->indexed)p->indexed=last;
}
lie_status lie_copy_index_update(lie_copy_index *p,const int32_t *v,uint32_t rows,lie_error *e) {
    if(!p || !context(p,v,rows))return fail(e,LIE_INVALID,"Invalid original copy index context");
    update(p,v,rows);return LIE_OK;
}
lie_status lie_copy_index_propose(lie_copy_index *p,const int32_t *v,uint32_t rows,uint32_t max_nodes,const int32_t **out,uint32_t *count,lie_error *e) {
    if(!p || !context(p,v,rows) || max_nodes>p->options.max_nodes ||
       !external(p,out,sizeof(*out),_Alignof(int32_t *)) || !external(p,count,sizeof(*count),_Alignof(uint32_t)) ||
       overlap(out,sizeof(*out),count,sizeof(*count)) || overlap(out,sizeof(*out),v,(size_t)rows*4) || overlap(count,sizeof(*count),v,(size_t)rows*4))
        return fail(e,LIE_INVALID,"Invalid original copy proposal");
    uint32_t best=0,begin=0,n=p->options.min_match;
    if((uint64_t)rows>=2*(uint64_t)n) {
        update(p,v,rows);bucket b=p->table[find(p,v+rows-n)];
        for(uint32_t id=b.latest;id;id=p->previous[id-1]) {
            uint64_t at=(uint64_t)(id-1)+n;uint32_t length=at<rows?rows-(uint32_t)at:0;
            if(length>max_nodes)length=max_nodes;
            if(length>best){best=length;begin=(uint32_t)at;if(best==max_nodes)break;}
        }
    }
    if(best<n)best=0;
    if(best)memcpy(p->proposal,v+begin,(size_t)best*4);
    *out=p->proposal;*count=best;return LIE_OK;
}
lie_status lie_copy_index_snapshot(lie_copy_index *p,lie_copy_index_status *out,lie_error *e) {
    if(!p || !external(p,out,sizeof(*out),_Alignof(lie_copy_index_status)))return fail(e,LIE_INVALID,"Invalid copy index status result");
    *out=(lie_copy_index_status){p->options.min_match,p->options.max_context,p->options.max_nodes,p->indexed,p->unique,p->bytes};return LIE_OK;
}
void lie_copy_index_close(lie_copy_index **out) {if(out){free(*out);*out=NULL;}}
