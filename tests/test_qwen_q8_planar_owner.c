/* SPDX-License-Identifier: MIT */
/* CPU-only lifetime/failure fixture: no device memory or numerical evidence. */
#include "lie/qwen_q8_planar_owner.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do {if(!(x)){fprintf(stderr,"Planar owner line %d: %s\n",__LINE__,#x);return 1;}}while(0)
typedef struct {
    int allocation,enqueue,drain,release,fail;
    char order[16];size_t used;
    lie_qwen_q8_planar_binding *out;
    bool early_publication;
} fake;
static void event(fake *f,char c) {f->order[f->used++]=c;}
static lie_status allocate(void *ctx,const lie_gpu_resource_request *r,void **out,lie_error *e) {
    (void)e;fake *f=ctx;++f->allocation;event(f,'a');
    if(r->kind!=LIE_GPU_DEVICE||r->bytes!=675430400||r->zero)return LIE_INVALID;
    *out=malloc(16);return f->fail==1?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_status release(void *ctx,lie_gpu_resource_kind k,void *p,lie_error *e) {
    (void)k;(void)e;fake *f=ctx;++f->release;event(f,'r');free(p);return LIE_OK;
}
static lie_status zero(void *ctx,lie_gpu_resource_kind k,void *p,size_t n,
    void *stream,bool asynchronous,lie_error *e) {
    (void)ctx;(void)k;(void)p;(void)n;(void)stream;(void)asynchronous;(void)e;
    /* Preparation must not request a redundant memset of the whole mirror. */
    return LIE_BACKEND_FAILED;
}
static lie_status drain(void *ctx,void *stream,lie_error *e) {
    (void)stream;(void)e;fake *f=ctx;++f->drain;event(f,'d');
    if(f->drain==1&&f->out->mirror)f->early_publication=true;
    return f->fail==3?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_status enqueue(void *ctx,const void *source,size_t sb,void *mirror,
    size_t mb,const lie_qwen_q8_planar_plan *p,void *stream,lie_error *e) {
    (void)e;fake *f=ctx;++f->enqueue;event(f,'e');
    if(f->out->mirror)f->early_publication=true;
    return source&&mirror&&sb==675430400&&mb==675430400&&
      lie_qwen_q8_planar_plan_valid(p)&&stream==(void *)(uintptr_t)16&&f->fail!=2?LIE_OK:LIE_BACKEND_FAILED;
}
int main(void) {
    const lie_qwen_dense_request good={LIE_GGUF_Q8_0,2560,248320,1,false,2560};
    void *source=malloc(16);CHECK(source);
    for(int failure=0;failure<4;++failure){
      lie_qwen_q8_planar_binding b={0};fake f={.fail=failure,.out=&b};
      const lie_gpu_resource_operations ops={.context=&f,.allocate=allocate,.zero=zero,.release=release,.drain=drain};
      lie_gpu_resource_options options={.abi_version=LIE_GPU_RESOURCES_ABI,.struct_bytes=sizeof(options)};
      lie_gpu_resources *owner=NULL;lie_error e={0};
      CHECK(lie_gpu_resources_open(0,(void *)(uintptr_t)16,&ops,&options,&owner,&e)==LIE_OK);
      CHECK(lie_qwen_q8_planar_prepare(owner,&good,source,675430400,675430399,enqueue,&f,&b,&e)==LIE_RESOURCE_LIMIT);
      CHECK(f.allocation==0&&!b.mirror);
      lie_qwen_dense_request bad=good;bad.rows=2;
      CHECK(lie_qwen_q8_planar_prepare(owner,&bad,source,675430400,675430400,enqueue,&f,&b,&e)==LIE_UNSUPPORTED);
      bad=good;bad.prefill=true;
      CHECK(lie_qwen_q8_planar_prepare(owner,&bad,source,675430400,675430400,enqueue,&f,&b,&e)==LIE_UNSUPPORTED);
      CHECK(lie_qwen_q8_planar_prepare(owner,&good,source,675430399,675430400,enqueue,&f,&b,&e)==LIE_INVALID);
      CHECK(f.allocation==0&&!b.mirror);
      const lie_status rc=lie_qwen_q8_planar_prepare(owner,&good,source,675430400,675430400,enqueue,&f,&b,&e);
      CHECK(!f.early_publication&&f.allocation==1);
      if(failure){CHECK(rc==LIE_BACKEND_FAILED&&!b.mirror&&!b.source);}
      else {
        CHECK(rc==LIE_OK&&b.source==source&&b.mirror&&f.enqueue==1&&f.drain==1);
        CHECK(!strcmp(f.order,"aed"));
        CHECK(lie_qwen_q8_planar_binding_matches(&b,source,&good,true));
        CHECK(!lie_qwen_q8_planar_binding_matches(&b,source,&good,false));
        CHECK(!lie_qwen_q8_planar_binding_matches(&b,(void *)(uintptr_t)16,&good,true));
        CHECK(!lie_qwen_q8_planar_binding_matches(&b,source,&bad,true));
        lie_gpu_resource_info info;
        CHECK(lie_gpu_resources_inspect(owner,&info,&e)==LIE_OK&&info.device_bytes==675430400);
        CHECK(lie_qwen_q8_planar_prepare(owner,&good,source,675430400,675430400,enqueue,&f,&b,&e)==LIE_INVALID);
        CHECK(f.allocation==1);
        CHECK(lie_gpu_resources_begin_scope(owner,&e)==LIE_OK);
        CHECK(lie_gpu_resources_close(&owner,&e)!=LIE_OK&&owner);
        CHECK(lie_gpu_resources_end_scope(owner,&e)==LIE_OK);
      }
      f.fail=0;
      CHECK(lie_gpu_resources_close(&owner,&e)==LIE_OK&&!owner&&f.release==1);
    }
    free(source);puts("CPU-only planar model owner lifetime/failure contract passed");return 0;
}
