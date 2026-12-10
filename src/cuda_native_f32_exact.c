/* SPDX-License-Identifier: MIT */
#include "cuda_native_f32_exact_internal.h"
#include "lie/weight_decode.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
lie_status lie_native_f32_exact_plan(const lie_native_f32_exact_entry *entries,
    uint32_t count,lie_native_f32_exact *out,lie_error *e) {
    if(!out||count>LIE_NATIVE_F32_EXACT_LIMIT||(count&&!entries))
        return fail(e,LIE_INVALID,"Invalid native FP32 exact storage plan");
    lie_native_f32_exact p={0};
    for(uint32_t i=0;i<count;++i) {
        const lie_native_f32_exact_entry *v=&entries[i];
        if(!((v->parts==1u&&v->n==512u)||(v->parts==2u&&v->n==96u))||
           (v->parts==1u&&v->indices[1])||
           (v->parts==2u&&v->indices[0]==v->indices[1]))
            return fail(e,LIE_INVALID,"Native FP32 exact storage shape is not admitted");
        for(uint32_t j=0;j<i;++j)for(uint32_t a=0;a<v->parts;++a)
            for(uint32_t b=0;b<entries[j].parts;++b)
                if(v->indices[a]==entries[j].indices[b])
                    return fail(e,LIE_INVALID,"Native FP32 exact storage repeats a source");
        p.entries[i]=*v;p.entries[i].eligible=0u;p.entries[i].offset=p.bytes;
        const uint64_t compact=(uint64_t)v->n*LIE_NATIVE_F32_EXACT_K*2u;
        const uint64_t source=compact*2u;
        /* These fixed geometries and count make every sum bounded (<256MiB).
         * Keep the size_t check explicit for host staging. */
        if(source>SIZE_MAX||compact>SIZE_MAX||compact>UINT64_MAX-p.bytes)
            return fail(e,LIE_RESOURCE_LIMIT,"Native FP32 exact storage size overflows");
        p.bytes+=compact;
        if(source>p.max_source_bytes)p.max_source_bytes=source;
        if(compact>p.max_compact_bytes)p.max_compact_bytes=compact;
    }
    p.count=count;*out=p;return LIE_OK;
}
lie_status lie_native_f32_exact_prepare(lie_native_f32_exact *p,
    const lie_native_f32_exact_ops *ops,void *opaque,lie_error *e) {
    if(!p||!ops||!ops->check||!ops->read||!ops->allocate||!ops->upload||
       !ops->retire||p->ready||p->allocation.data||p->allocation.bytes)
        return fail(e,LIE_INVALID,"Invalid native FP32 exact preparation state");
    lie_native_f32_exact checked;
    lie_status s=lie_native_f32_exact_plan(p->entries,p->count,&checked,e);
    if(s!=LIE_OK)return s;
    if(checked.bytes!=p->bytes||checked.max_source_bytes!=p->max_source_bytes||
       checked.max_compact_bytes!=p->max_compact_bytes)
        return fail(e,LIE_INVALID,"Native FP32 exact storage plan changed");
    for(uint32_t i=0;i<p->count;++i)
        if(p->entries[i].offset!=checked.entries[i].offset||p->entries[i].eligible)
            return fail(e,LIE_INVALID,"Native FP32 exact entry changed before preparation");
    s=ops->check(opaque,e);if(s!=LIE_OK)return s;
    if(!p->count){p->ready=1u;return LIE_OK;}
    unsigned char *source=malloc((size_t)p->max_source_bytes);
    uint16_t *compact=malloc((size_t)p->max_compact_bytes);
    if(!source||!compact) {
        free(source);free(compact);
        return fail(e,LIE_RESOURCE_LIMIT,"Cannot allocate bounded native FP32 staging");
    }
    void *device=NULL;
    s=ops->allocate(opaque,p->bytes,&device,e);
    /* Retain even a malformed allocator's partial handle for checked close. */
    if(device)p->allocation=(lie_cuda_span){device,p->bytes};
    if(s==LIE_OK&&!device)s=fail(e,LIE_BACKEND_FAILED,"Native FP32 allocator returned no storage");
    for(uint32_t i=0;s==LIE_OK&&i<p->count;++i) {
        lie_native_f32_exact_entry *v=&p->entries[i];
        const size_t elements=(size_t)v->n*LIE_NATIVE_F32_EXACT_K;
        const size_t child_bytes=elements*4u/v->parts;
        for(uint32_t j=0;s==LIE_OK&&j<v->parts;++j)
            s=ops->read(opaque,v->indices[j],source+(size_t)j*child_bytes,child_bytes,e);
        if(s!=LIE_OK)break;
        const lie_weight_status decoded=lie_weight_decode_bf16_exact(
            LIE_WEIGHT_ENCODING_F32,source,elements*4u,elements,compact,elements);
        if(decoded==LIE_WEIGHT_INEXACT||decoded==LIE_WEIGHT_NONFINITE)continue;
        if(decoded!=LIE_WEIGHT_OK) {
            s=fail(e,LIE_BACKEND_FAILED,"Native FP32 exact decoder rejected valid geometry");
            break;
        }
        const lie_cuda_span destination={
            (unsigned char *)device+(size_t)v->offset,(uint64_t)elements*2u};
        s=ops->upload(opaque,destination,compact,e);
        if(s==LIE_OK)v->eligible=1u;
    }
    free(source);free(compact);
    if(s==LIE_OK)s=ops->check(opaque,e);
    if(s==LIE_OK)p->ready=1u;
    return s;
}
lie_status lie_native_f32_exact_close(lie_native_f32_exact *p,
    const lie_native_f32_exact_ops *ops,void *opaque,lie_error *e) {
    if(!p||!ops||!ops->retire)
        return fail(e,LIE_INVALID,"Invalid native FP32 exact close request");
    /* Invalidate borrows before retirement. A failed retirement retains the
     * original allocation identity for the creator's next checked close. */
    p->ready=0u;
    if(p->allocation.data) {
        lie_status s=ops->retire(opaque,p->allocation,e);if(s!=LIE_OK)return s;
        p->allocation=(lie_cuda_span){0};
    }
    for(uint32_t i=0;i<p->count;++i)p->entries[i].eligible=0u;
    return LIE_OK;
}
