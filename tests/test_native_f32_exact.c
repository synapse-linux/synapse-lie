/* SPDX-License-Identifier: MIT */
/* Synthetic storage/lifetime fixture. No GPU and no CPU matrix/model forward. */
#include "../src/cuda_native_f32_exact_internal.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

typedef struct {
    unsigned checks,reads,allocations,uploads,retirements,live;
    unsigned fail_check,fail_read,fail_upload,fail_retire,fail_allocate;
    unsigned defect,short_allocate;
    uint64_t source_bytes,upload_bytes;
} fixture;
static uint16_t value(size_t i,uint32_t index) {
    const uint16_t edge[]={0u,0x8000u,0x0001u,0x8001u,0x0080u,0x7f7fu,0xff7fu,0x3f80u,0xbfc0u};
    return edge[(i+index)% (sizeof(edge)/sizeof(*edge))];
}
static lie_status check(void *opaque,lie_error *e) {
    (void)e;fixture *f=opaque;
    return ++f->checks==f->fail_check?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_status read_source(void *opaque,uint32_t index,void *out,size_t bytes,lie_error *e) {
    (void)e;fixture *f=opaque;
    if(++f->reads==f->fail_read)return LIE_BACKEND_FAILED;
    assert(index==5u||index==6u||index==8u);
    assert(bytes==(size_t)(index==8u?512u:48u)*2560u*4u);
    unsigned char *p=out;
    for(size_t i=0;i<bytes/4u;++i) {
        const uint16_t h=value(i,index);
        p[i*4u]=p[i*4u+1u]=0u;p[i*4u+2u]=(unsigned char)h;p[i*4u+3u]=(unsigned char)(h>>8);
    }
    /* Last value of the SECOND GDN child: an early-child/sample checker
     * would miss this defect and incorrectly expose the joined view. */
    if(index==6u&&f->defect==1u)p[bytes-4u]=1u;
    if(index==6u&&f->defect==2u){p[bytes-2u]=0x80u;p[bytes-1u]=0x7fu;}
    f->source_bytes+=bytes;return LIE_OK;
}
static lie_status allocate(void *opaque,uint64_t bytes,void **out,lie_error *e) {
    (void)e;fixture *f=opaque;++f->allocations;
    if(f->fail_allocate)return LIE_RESOURCE_LIMIT;
    if(f->short_allocate)return LIE_OK; /* malformed empty allocation */
    *out=malloc((size_t)bytes);assert(*out);++f->live;return LIE_OK;
}
static lie_status upload(void *opaque,lie_cuda_span span,const void *source,lie_error *e) {
    (void)e;fixture *f=opaque;
    if(++f->uploads==f->fail_upload)return LIE_BACKEND_FAILED;
    memcpy(span.data,source,(size_t)span.bytes);f->upload_bytes+=span.bytes;return LIE_OK;
}
static lie_status retire(void *opaque,lie_cuda_span span,lie_error *e) {
    (void)e;fixture *f=opaque;++f->retirements;assert(f->live==1u&&span.data&&span.bytes);
    if(f->fail_retire){f->fail_retire=0u;return LIE_BACKEND_FAILED;}
    free(span.data);--f->live;return LIE_OK;
}
static const lie_native_f32_exact_ops ops={check,read_source,allocate,upload,retire};
static const lie_native_f32_exact_entry sources[]={
    {.indices={8u,0u},.parts=1u,.n=512u},
    {.indices={5u,6u},.parts=2u,.n=96u}};
static lie_native_f32_exact plan(void) {
    lie_native_f32_exact p={0};
    assert(lie_native_f32_exact_plan(sources,2u,&p,NULL)==LIE_OK);
    assert(p.bytes==UINT64_C(608)*2560u*2u&&p.count==2u&&!p.ready);
    assert(p.max_source_bytes==UINT64_C(512)*2560u*4u);
    assert(p.max_compact_bytes==p.max_source_bytes/2u);
    assert(p.entries[1].offset==p.max_compact_bytes);return p;
}
static void full_values_and_fallbacks(void) {
    for(unsigned defect=0;defect<3u;++defect) {
        lie_native_f32_exact p=plan();fixture f={.defect=defect};
        assert(lie_native_f32_exact_prepare(&p,&ops,&f,NULL)==LIE_OK);
        assert(p.ready&&f.checks==2u&&f.reads==3u&&f.allocations==1u&&f.live==1u);
        assert(p.allocation.bytes==p.bytes&&f.source_bytes==p.bytes*2u);
        assert(p.entries[0].eligible==1u&&p.entries[1].eligible==!defect);
        assert(f.uploads==(defect?1u:2u));
        for(unsigned j=0;j<2u;++j)if(p.entries[j].eligible) {
            const lie_native_f32_exact_entry *v=&p.entries[j];
            const uint16_t *data=(const void *)((const unsigned char *)p.allocation.data+v->offset);
            const size_t per_child=(size_t)v->n*2560u/v->parts;
            for(size_t i=0;i<(size_t)v->n*2560u;++i)
                assert(data[i]==value(i%per_child,v->indices[i/per_child]));
        }
        assert(lie_native_f32_exact_prepare(&p,&ops,&f,NULL)==LIE_INVALID);
        void *original=p.allocation.data;f.fail_retire=1u;
        assert(lie_native_f32_exact_close(&p,&ops,&f,NULL)==LIE_BACKEND_FAILED);
        assert(!p.ready&&p.allocation.data==original&&f.live==1u);
        assert(lie_native_f32_exact_close(&p,&ops,&f,NULL)==LIE_OK);
        assert(!p.ready&&!p.allocation.data&&!f.live);
        assert(lie_native_f32_exact_close(&p,&ops,&f,NULL)==LIE_OK&&f.retirements==2u);
    }
}
static void failures(void) {
    for(unsigned failure=0;failure<9u;++failure) {
        fixture f={0};lie_native_f32_exact p=plan();
        if(failure==0u)f.fail_check=1u;
        if(failure==1u)f.fail_check=2u;
        if(failure==2u)f.fail_read=1u;
        if(failure==3u)f.fail_read=3u;
        if(failure==4u)f.fail_upload=1u;
        if(failure==5u)f.fail_upload=2u;
        if(failure==6u)f.fail_allocate=1u;
        if(failure==7u)f.short_allocate=1u;
        if(failure==8u)p.entries[1].offset++;
        const lie_status s=lie_native_f32_exact_prepare(&p,&ops,&f,NULL);
        assert(s!=LIE_OK&&!p.ready);
        if(failure==0u||failure==8u)assert(!f.reads&&!f.allocations);
        assert(lie_native_f32_exact_close(&p,&ops,&f,NULL)==LIE_OK&&!f.live);
    }
}
static void rejected_plans(void) {
    lie_native_f32_exact out,saved;memset(&out,0xa5,sizeof(out));saved=out;
    lie_native_f32_exact_entry entries[2];
    for(unsigned i=0;i<6u;++i) {
        memcpy(entries,sources,sizeof(entries));
        if(i==0u)entries[0].n=511u;
        if(i==1u)entries[1].parts=1u;
        if(i==2u)entries[1].indices[1]=entries[1].indices[0];
        if(i==3u)entries[1].indices[1]=entries[0].indices[0];
        if(i==4u)entries[0].parts=3u;
        if(i==5u)entries[0].indices[1]=9u;
        assert(lie_native_f32_exact_plan(entries,2u,&out,NULL)==LIE_INVALID);
        assert(!memcmp(&out,&saved,sizeof(out)));
    }
    assert(lie_native_f32_exact_plan(NULL,LIE_NATIVE_F32_EXACT_LIMIT+1u,&out,NULL)==LIE_INVALID);
    assert(!memcmp(&out,&saved,sizeof(out)));
    fixture f={0};assert(lie_native_f32_exact_plan(NULL,0u,&out,NULL)==LIE_OK);
    assert(lie_native_f32_exact_prepare(&out,&ops,&f,NULL)==LIE_OK);
    assert(out.ready&&!f.allocations&&!f.reads&&!f.uploads);
    assert(lie_native_f32_exact_close(&out,&ops,&f,NULL)==LIE_OK);
}
int main(void) {
    full_values_and_fallbacks();failures();rejected_plans();
    puts("Native FP32 exact storage: full values, joined fallback, bounded planning and failure retirement PASS (HOST ONLY)");
    return 0;
}
