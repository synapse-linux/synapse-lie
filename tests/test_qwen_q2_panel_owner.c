/* SPDX-License-Identifier: MIT */
/* CPU-only synthetic resource addresses. No device allocation/model forward. */
#include "lie/qwen_q2_panel_owner.h"
#include "lie/gguf.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do { if(!(x)){fprintf(stderr,"Q2 owner line %d: %s\n",__LINE__,#x);exit(1);} } while(0)
#define BYTES ((size_t)330301440)
typedef struct {
    uintptr_t next;
    unsigned allocations, drains, releases, packs, live, host_live, fail_release_at;
    char fail;
    bool partial, fail_host, reenter;
    lie_qwen_q2_panel_owner *owner;
    lie_qwen_q2_panel_view *published;
    lie_status reentry_status;
} fake;
static lie_status allocate(void *ctx,const lie_gpu_resource_request *q,void **out,lie_error *e) {
    (void)e;fake *f=ctx;++f->allocations;
    CHECK(q->kind==LIE_GPU_DEVICE&&q->bytes>=BYTES&&!q->zero);
    if(f->fail!='a'||f->partial){*out=(void *)f->next;f->next+=UINT64_C(1073741824);++f->live;}
    return f->fail=='a'?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_status zero(void *ctx,lie_gpu_resource_kind kind,void *p,size_t n,
    void *stream,bool asynchronous,lie_error *e) {
    (void)ctx;(void)kind;(void)p;(void)n;(void)stream;(void)asynchronous;(void)e;
    CHECK(false);return LIE_BACKEND_FAILED;
}
static lie_status release(void *ctx,lie_gpu_resource_kind kind,void *p,lie_error *e) {
    (void)e;fake *f=ctx;CHECK(kind==LIE_GPU_DEVICE&&p&&f->live);++f->releases;
    if(f->fail=='r'||f->releases==f->fail_release_at)return LIE_BACKEND_FAILED;
    --f->live;return LIE_OK;
}
static lie_status drain(void *ctx,void *stream,lie_error *e) {
    (void)e;fake *f=ctx;CHECK(stream==(void *)(uintptr_t)32);++f->drains;
    if(f->published)CHECK(!f->published->mirror);
    return f->fail=='d'?LIE_BACKEND_FAILED:LIE_OK;
}
static void *host_allocate(void *ctx,size_t n) {
    fake *f=ctx;if(f->fail_host)return NULL;
    void *p=malloc(n);if(p)++f->host_live;return p;
}
static void host_release(void *ctx,void *p) {
    fake *f=ctx;CHECK(f->host_live&&p);--f->host_live;free(p);
}
static lie_gpu_resources *root(fake *f,uint32_t device) {
    const lie_gpu_resource_operations ops={f,allocate,zero,release,drain};
    const lie_gpu_resource_options options={.abi_version=LIE_GPU_RESOURCES_ABI,
        .struct_bytes=sizeof(options)};
    lie_gpu_resources *r=NULL;
    CHECK(lie_gpu_resources_open(device,(void *)(uintptr_t)32,&ops,&options,&r,NULL)==LIE_OK);
    return r;
}
static void *take(lie_gpu_resources *r,size_t bytes) {
    const lie_gpu_resource_request q={.kind=LIE_GPU_DEVICE,.bytes=bytes,.release_order=100};
    void *out=NULL;CHECK(lie_gpu_resources_take(r,&q,&out,NULL)==LIE_OK);return out;
}
static lie_qwen_q2_panel_options options(fake *f,uint32_t slots,uint64_t budget) {
    return (lie_qwen_q2_panel_options){.abi_version=LIE_QWEN_Q2_PANEL_OWNER_ABI,
      .struct_bytes=sizeof(lie_qwen_q2_panel_options),.slots=slots,
      .generation=127,.mirror_budget=budget,.allocator={f,host_allocate,host_release}};
}
static lie_qwen_q2_panel_source source(const void *p) {
    return (lie_qwen_q2_panel_source){p,BYTES,LIE_GGUF_Q2_K,512,2560,640,127};
}
static lie_status pack(void *ctx,const lie_qwen_q2_panel_source *s,void *mirror,
    const lie_qwen_q2_panel_plan *p,void *stream,lie_error *e) {
    (void)e;fake *f=ctx;++f->packs;
    CHECK(s->source&&mirror&&s->source!=mirror&&s->generation==127);
    CHECK(lie_qwen_q2_panel_plan_valid(p)&&p->source_bytes==BYTES&&p->mirror_bytes==BYTES);
    CHECK(stream==(void *)(uintptr_t)32);
    if(f->published)CHECK(!f->published->mirror);
    if(f->reenter){lie_qwen_q2_panel_info info;
      f->reentry_status=lie_qwen_q2_panel_inspect(f->owner,&info,NULL);}
    return f->fail=='p'?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_qwen_q2_panel_info inspect(lie_qwen_q2_panel_owner *o) {
    lie_qwen_q2_panel_info i;CHECK(lie_qwen_q2_panel_inspect(o,&i,NULL)==LIE_OK);return i;
}
static void cleanup(lie_qwen_q2_panel_owner **o,lie_gpu_resources **p,fake *a,fake *b) {
    b->published=NULL;b->fail=0;
    CHECK(lie_qwen_q2_panel_close(o,NULL)==LIE_OK&&!*o&&!b->live&&!b->host_live);
    CHECK(lie_gpu_resources_close(p,NULL)==LIE_OK&&!*p&&!a->live);
}
static void plans(void) {
    lie_qwen_q2_panel_plan p={0};
    CHECK(lie_qwen_q2_panel_plan_make(LIE_GGUF_Q2_K,2560,640,512,&p));
    CHECK(lie_qwen_q2_panel_plan_valid(&p)&&p.source_bytes==BYTES&&p.physical_k==768);
    CHECK(p.pack_grid==10240&&p.pack_threads==256&&p.panel_bytes==32256&&p.panel_rows==128);
    lie_qwen_q2_panel_plan sentinel=p;
    CHECK(!lie_qwen_q2_panel_plan_make(LIE_GGUF_Q8_0,2560,640,512,&p));
    CHECK(!memcmp(&p,&sentinel,sizeof p));
    CHECK(!lie_qwen_q2_panel_plan_make(LIE_GGUF_Q2_K,SIZE_MAX,640,512,&p));
    CHECK(!lie_qwen_q2_panel_plan_make(LIE_GGUF_Q2_K,2560,SIZE_MAX,512,&p));
    CHECK(!lie_qwen_q2_panel_plan_make(LIE_GGUF_Q2_K,2560,640,511,&p));
    CHECK(!lie_qwen_q2_panel_plan_make(LIE_GGUF_Q2_K,2560,640,512,NULL));
    p.pack_grid--;CHECK(!lie_qwen_q2_panel_plan_valid(&p));p=sentinel;
    p.mirror_bytes--;CHECK(!lie_qwen_q2_panel_plan_valid(&p));
}
static void ownership_and_budget(void) {
    fake a={.next=UINT64_C(0x1000000000)},b={.next=UINT64_C(0x8000000000)};
    lie_gpu_resources *parent=root(&a,3),*child=root(&b,3);
    const void *raw=take(parent,BYTES+4096),*other=take(parent,BYTES+4096);
    CHECK(lie_gpu_resources_validate_span(parent,LIE_GPU_DEVICE,raw,BYTES+4096,NULL)==LIE_OK);
    CHECK(lie_gpu_resources_validate_span(parent,LIE_GPU_DEVICE,(void *)((uintptr_t)raw+4),BYTES,NULL)==LIE_OK);
    CHECK(lie_gpu_resources_validate_span(parent,LIE_GPU_PINNED,raw,BYTES,NULL)==LIE_INVALID);
    CHECK(lie_gpu_resources_validate_span(parent,LIE_GPU_DEVICE,raw,BYTES+4097,NULL)==LIE_INVALID);
    CHECK(lie_gpu_resources_validate_span(parent,LIE_GPU_DEVICE,raw,0,NULL)==LIE_INVALID);
    CHECK(lie_gpu_resources_validate_span(parent,LIE_GPU_DEVICE,(void *)(UINTPTR_MAX-3),8,NULL)==LIE_INVALID);
    lie_qwen_q2_panel_owner *o=NULL;lie_qwen_q2_panel_options q=options(&b,2,BYTES);
    lie_qwen_q2_panel_options bad=q;bad.slots=49;
    CHECK(lie_qwen_q2_panel_owner_open(parent,&child,&bad,&o,NULL)==LIE_INVALID&&child&&!o);
    bad=q;bad.generation=0;
    CHECK(lie_qwen_q2_panel_owner_open(parent,&child,&bad,&o,NULL)==LIE_INVALID);
    b.fail_host=true;
    CHECK(lie_qwen_q2_panel_owner_open(parent,&child,&q,&o,NULL)==LIE_RESOURCE_LIMIT&&child&&!o);
    b.fail_host=false;
    CHECK(lie_qwen_q2_panel_owner_open(parent,&child,&q,&o,NULL)==LIE_OK&&!child&&o);
    CHECK(lie_gpu_resources_close(&parent,NULL)==LIE_INVALID&&parent);
    CHECK(lie_gpu_resources_release(parent,(void *)raw,true,NULL)==LIE_INVALID);
    lie_qwen_q2_panel_source s=source(raw);lie_qwen_q2_panel_view v={0},unused={0};
    b.published=&v;b.owner=o;b.reenter=true;
    lie_qwen_q2_panel_source wrong=s;wrong.generation--;
    CHECK(lie_qwen_q2_panel_prepare(o,0,&wrong,pack,&b,&v,NULL)==LIE_INVALID);
    wrong=s;wrong.source_bytes--;
    CHECK(lie_qwen_q2_panel_prepare(o,0,&wrong,pack,&b,&v,NULL)==LIE_INVALID);
    wrong=s;wrong.source=(void *)(uintptr_t)64;
    CHECK(lie_qwen_q2_panel_prepare(o,0,&wrong,pack,&b,&v,NULL)==LIE_INVALID);
    wrong=s;wrong.storage_type=LIE_GGUF_IQ2_XXS;
    CHECK(lie_qwen_q2_panel_prepare(o,0,&wrong,pack,&b,&v,NULL)==LIE_UNSUPPORTED);
    CHECK(!b.allocations&&!b.packs&&!v.mirror);
    CHECK(lie_qwen_q2_panel_prepare(o,0,&s,pack,&b,&v,NULL)==LIE_OK&&v.mirror);
    CHECK(b.allocations==1&&b.packs==1&&b.drains==1&&b.reentry_status==LIE_BACKEND_FAILED);
    b.published=NULL;
    lie_qwen_q2_panel_view again={0};
    CHECK(lie_qwen_q2_panel_prepare(o,0,&s,pack,&b,&again,NULL)==LIE_OK);
    CHECK(again.mirror==v.mirror&&b.allocations==1&&b.packs==1&&b.drains==1);
    CHECK(lie_qwen_q2_panel_prepare(o,1,&s,pack,&b,&unused,NULL)==LIE_INVALID&&!unused.mirror);
    lie_qwen_q2_panel_source s2=source(other);
    CHECK(lie_qwen_q2_panel_prepare(o,0,&s2,pack,&b,&unused,NULL)==LIE_INVALID);
    CHECK(lie_qwen_q2_panel_prepare(o,1,&s2,pack,&b,&unused,NULL)==LIE_RESOURCE_LIMIT);
    CHECK(b.allocations==1&&b.packs==1&&!unused.mirror);
    CHECK(inspect(o).allocated_bytes==BYTES&&inspect(o).ready_bytes==BYTES&&inspect(o).reuse_hits==1);
    lie_qwen_q2_panel_borrow borrow={0};
    CHECK(lie_qwen_q2_panel_acquire(o,&borrow,NULL)==LIE_INVALID);
    CHECK(lie_qwen_q2_panel_seal(o,NULL)==LIE_OK);
    CHECK(lie_qwen_q2_panel_prepare(o,0,&s,pack,&b,&unused,NULL)==LIE_INVALID);
    CHECK(lie_qwen_q2_panel_acquire(o,&borrow,NULL)==LIE_OK);
    const lie_qwen_routed_request r={LIE_QWEN_ROUTED_Q2_SCALED_HALF,LIE_GGUF_Q2_K,48,227,2560,640,false};
    CHECK(lie_qwen_q2_panel_lookup(o,&borrow,0,raw,&r,2048,true,true,&unused,NULL)==LIE_OK);
    CHECK(unused.mirror==v.mirror);
    unused=(lie_qwen_q2_panel_view){0};
    CHECK(lie_qwen_q2_panel_lookup(o,&borrow,1,other,&r,2048,true,true,&unused,NULL)==LIE_UNSUPPORTED);
    CHECK(lie_qwen_q2_panel_lookup(o,&borrow,0,raw,&r,1,true,true,&unused,NULL)==LIE_UNSUPPORTED);
    CHECK(lie_qwen_q2_panel_lookup(o,&borrow,0,raw,&r,2048,false,true,&unused,NULL)==LIE_UNSUPPORTED);
    CHECK(lie_qwen_q2_panel_lookup(o,&borrow,0,raw,&r,2048,true,false,&unused,NULL)==LIE_UNSUPPORTED);
    CHECK(lie_qwen_q2_panel_lookup(o,&borrow,0,other,&r,2048,true,true,&unused,NULL)==LIE_INVALID);
    lie_qwen_routed_request mutated=r;mutated.tile_rows=64;
    CHECK(lie_qwen_q2_panel_lookup(o,&borrow,0,raw,&mutated,2048,true,true,&unused,NULL)==LIE_UNSUPPORTED);
    mutated=r;mutated.packed=true;
    CHECK(lie_qwen_q2_panel_lookup(o,&borrow,0,raw,&mutated,2048,true,true,&unused,NULL)==LIE_UNSUPPORTED);
    CHECK(!unused.mirror);
    lie_qwen_q2_panel_borrow copy=borrow;
    lie_qwen_q2_panel_borrow foreign=borrow;foreign.owner=(void *)parent;
    CHECK(lie_qwen_q2_panel_drop(o,&foreign,NULL)==LIE_INVALID);
    foreign=borrow;foreign.generation++;
    CHECK(lie_qwen_q2_panel_drop(o,&foreign,NULL)==LIE_INVALID);
    CHECK(lie_qwen_q2_panel_close(&o,NULL)==LIE_INVALID&&o&&!b.releases);
    CHECK(lie_qwen_q2_panel_drop(o,&borrow,NULL)==LIE_OK&&!borrow.ticket);
    CHECK(lie_qwen_q2_panel_drop(o,&copy,NULL)==LIE_INVALID);
    CHECK(lie_qwen_q2_panel_lookup(o,&copy,0,raw,&r,2048,true,true,&unused,NULL)==LIE_INVALID);
    cleanup(&o,&parent,&a,&b);
}
static void failed_preparations(void) {
    for(unsigned failure=0;failure<4;++failure) {
        fake a={.next=UINT64_C(0x1000000000)},b={.next=UINT64_C(0x8000000000)};
        lie_gpu_resources *parent=root(&a,0),*child=root(&b,0);
        lie_qwen_q2_panel_source s=source(take(parent,BYTES));
        lie_qwen_q2_panel_owner *o=NULL;const lie_qwen_q2_panel_options q=options(&b,1,BYTES);
        CHECK(lie_qwen_q2_panel_owner_open(parent,&child,&q,&o,NULL)==LIE_OK);
        b.fail=failure<2?'a':failure==2?'p':'d';b.partial=failure==1;
        lie_qwen_q2_panel_view v={0};b.published=&v;
        CHECK(lie_qwen_q2_panel_prepare(o,0,&s,pack,&b,&v,NULL)==LIE_BACKEND_FAILED);
        CHECK(!v.mirror&&!inspect(o).ready_slots&&inspect(o).failed);
        CHECK(inspect(o).allocated_bytes==(failure==0?0:BYTES));
        CHECK(b.allocations==1&&b.packs==(failure<2?0:1));
        CHECK(lie_qwen_q2_panel_prepare(o,0,&s,pack,&b,&v,NULL)==LIE_BACKEND_FAILED);
        CHECK(b.allocations==1&&lie_qwen_q2_panel_seal(o,NULL)==LIE_BACKEND_FAILED);
        cleanup(&o,&parent,&a,&b);
    }
}
typedef struct {lie_qwen_q2_panel_owner *o;lie_status status;} thread_arg;
static void *wrong_thread(void *p) {
    thread_arg *a=p;lie_qwen_q2_panel_info info;
    a->status=lie_qwen_q2_panel_inspect(a->o,&info,NULL);return NULL;
}
static void full_bank_and_retirement(void) {
    fake a={.next=UINT64_C(0x1000000000)},b={.next=UINT64_C(0x8000000000)};
    lie_gpu_resources *parent=root(&a,3),*child=root(&b,3);
    const lie_qwen_q2_panel_options q=options(&b,48,(uint64_t)BYTES*48);
    lie_qwen_q2_panel_owner *o=NULL;
    CHECK(lie_qwen_q2_panel_owner_open(parent,&child,&q,&o,NULL)==LIE_OK);
    for(uint32_t slot=0;slot<48;++slot) {
        lie_qwen_q2_panel_source s=source(take(parent,BYTES));
        lie_qwen_q2_panel_view v={0};
        CHECK(lie_qwen_q2_panel_prepare(o,slot,&s,pack,&b,&v,NULL)==LIE_OK);
        CHECK(v.source==s.source&&v.mirror&&inspect(o).ready_slots==slot+1);
    }
    CHECK(inspect(o).allocated_bytes==UINT64_C(15854469120)&&inspect(o).pack_calls==48);
    thread_arg athread={o,LIE_OK};pthread_t t;
    CHECK(!pthread_create(&t,NULL,wrong_thread,&athread)&&!pthread_join(t,NULL));
    CHECK(athread.status==LIE_WRONG_OWNER);
    CHECK(lie_qwen_q2_panel_seal(o,NULL)==LIE_OK);
    lie_qwen_q2_panel_borrow borrows[65]={{0}};
    for(unsigned i=0;i<64;++i)CHECK(lie_qwen_q2_panel_acquire(o,&borrows[i],NULL)==LIE_OK);
    CHECK(lie_qwen_q2_panel_acquire(o,&borrows[64],NULL)==LIE_RESOURCE_LIMIT);
    CHECK(inspect(o).borrowers==64&&lie_qwen_q2_panel_close(&o,NULL)==LIE_INVALID);
    for(unsigned i=0;i<64;++i)CHECK(lie_qwen_q2_panel_drop(o,&borrows[i],NULL)==LIE_OK);
    b.fail='d';
    CHECK(lie_qwen_q2_panel_close(&o,NULL)==LIE_BACKEND_FAILED&&o&&b.live==48);
    CHECK(lie_gpu_resources_close(&parent,NULL)==LIE_INVALID);
    b.fail='r';
    CHECK(lie_qwen_q2_panel_close(&o,NULL)==LIE_BACKEND_FAILED&&o&&b.live==48);
    CHECK(lie_qwen_q2_panel_acquire(o,&borrows[0],NULL)==LIE_BACKEND_FAILED);
    CHECK(inspect(o).closing&&inspect(o).allocated_bytes==UINT64_C(15854469120));
    b.fail=0;b.fail_release_at=b.releases+3;
    CHECK(lie_qwen_q2_panel_close(&o,NULL)==LIE_BACKEND_FAILED&&o&&b.live==46);
    CHECK(inspect(o).allocated_bytes==(uint64_t)BYTES*46);
    b.fail_release_at=0;
    cleanup(&o,&parent,&a,&b);
    CHECK(b.releases==50&&a.releases==48);
}
static void source_failure_retains_borrows(void) {
    fake a={.next=UINT64_C(0x1000000000)},b={.next=UINT64_C(0x8000000000)};
    lie_gpu_resources *parent=root(&a,0),*child=root(&b,0);
    lie_qwen_q2_panel_source s=source(take(parent,BYTES));
    lie_qwen_q2_panel_owner *o=NULL;const lie_qwen_q2_panel_options q=options(&b,1,BYTES);
    CHECK(lie_qwen_q2_panel_owner_open(parent,&child,&q,&o,NULL)==LIE_OK);
    lie_qwen_q2_panel_view view={0};
    CHECK(lie_qwen_q2_panel_prepare(o,0,&s,pack,&b,&view,NULL)==LIE_OK);
    CHECK(lie_qwen_q2_panel_seal(o,NULL)==LIE_OK);
    lie_qwen_q2_panel_borrow ticket={0},extra={0};
    CHECK(lie_qwen_q2_panel_acquire(o,&ticket,NULL)==LIE_OK);
    a.fail='a';void *unexpected=NULL;
    const lie_gpu_resource_request r={.kind=LIE_GPU_DEVICE,.bytes=BYTES,.release_order=100};
    CHECK(lie_gpu_resources_take(parent,&r,&unexpected,NULL)==LIE_BACKEND_FAILED&&!unexpected);
    CHECK(lie_qwen_q2_panel_acquire(o,&extra,NULL)==LIE_BACKEND_FAILED&&!extra.ticket);
    CHECK(lie_qwen_q2_panel_close(&o,NULL)==LIE_INVALID&&o);
    CHECK(lie_qwen_q2_panel_drop(o,&ticket,NULL)==LIE_OK);
    a.fail=0;cleanup(&o,&parent,&a,&b);
}
static void empty_and_incompatible(void) {
    fake a={.next=UINT64_C(0x1000000000)},b={.next=UINT64_C(0x8000000000)};
    lie_gpu_resources *parent=root(&a,0),*child=root(&b,1);
    lie_qwen_q2_panel_owner *o=NULL;lie_qwen_q2_panel_options q=options(&b,1,1);
    CHECK(lie_qwen_q2_panel_owner_open(parent,&child,&q,&o,NULL)==LIE_INVALID&&child&&!o);
    CHECK(lie_gpu_resources_close(&child,NULL)==LIE_OK);
    child=root(&b,0);
    CHECK(lie_qwen_q2_panel_owner_open(parent,&child,&q,&o,NULL)==LIE_OK);
    CHECK(lie_qwen_q2_panel_seal(o,NULL)==LIE_OK);
    CHECK(inspect(o).ready_slots==0&&inspect(o).allocated_bytes==0);
    cleanup(&o,&parent,&a,&b);
}
int main(void) {
    plans();ownership_and_budget();failed_preparations();full_bank_and_retirement();
    source_failure_retains_borrows();empty_and_incompatible();
    puts("CPU-only Q2 panel budget, identity, publication and retirement checks passed");
    return 0;
}
