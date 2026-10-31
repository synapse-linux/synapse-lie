/* SPDX-License-Identifier: MIT */
/* CPU-only fake GPU addresses: tests lifetime/admission, not GPU numerics. */
#include "lie/qwen_hc_up_panel_model.h"
#include "lie/gguf.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#define CHECK(x) do {if(!(x)){fprintf(stderr,"HC owner line %d: %s\n",__LINE__,#x);exit(1);}} while(0)
#define BYTES UINT64_C(6553600)
#define GIB UINT64_C(1073741824)
typedef struct {
    uintptr_t next;
    unsigned live,allocations,releases,drains,packs,fail_release;
    char fail;
    bool partial;
    lie_gpu_weight_mirror_owner *owner;
    lie_gpu_weight_mirror_view *unpublished;
} fake;
static lie_status allocate(void *ctx,const lie_gpu_resource_request *q,void **out,lie_error *e) {
    (void)e;fake *f=ctx;CHECK(q->kind==LIE_GPU_DEVICE&&!q->zero);++f->allocations;
    if(f->fail!='a'||f->partial){*out=(void *)f->next;f->next+=BYTES+4096;++f->live;}
    return f->fail=='a'?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_status release(void *ctx,lie_gpu_resource_kind kind,void *p,lie_error *e) {
    (void)e;fake *f=ctx;CHECK(kind==LIE_GPU_DEVICE&&p&&f->live);++f->releases;
    if(f->fail=='r'||f->releases==f->fail_release)return LIE_BACKEND_FAILED;
    --f->live;return LIE_OK;
}
static lie_status drain(void *ctx,void *stream,lie_error *e) {
    (void)e;fake *f=ctx;CHECK(stream==(void *)(uintptr_t)32);++f->drains;
    if(f->unpublished)CHECK(!f->unpublished->mirror);
    return f->fail=='d'?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_status zero(void *ctx,lie_gpu_resource_kind kind,void *p,size_t n,
    void *stream,bool asynchronous,lie_error *e) {
    (void)ctx;(void)kind;(void)p;(void)n;(void)stream;(void)asynchronous;(void)e;
    CHECK(false);return LIE_BACKEND_FAILED;
}
static lie_gpu_resources *root(fake *f) {
    const lie_gpu_resource_operations ops={.context=f,.allocate=allocate,.zero=zero,.release=release,.drain=drain};
    const lie_gpu_resource_options options={.abi_version=1,.struct_bytes=sizeof options};
    lie_gpu_resources *r=NULL;CHECK(lie_gpu_resources_open(0,(void *)(uintptr_t)32,&ops,&options,&r,NULL)==LIE_OK);return r;
}
static void *take(lie_gpu_resources *r) {
    const lie_gpu_resource_request q={.kind=LIE_GPU_DEVICE,.bytes=BYTES,.release_order=100};
    void *p=NULL;CHECK(lie_gpu_resources_take(r,&q,&p,NULL)==LIE_OK);return p;
}
static lie_gpu_weight_mirror_options options(unsigned slots,uint64_t bytes) {
    return (lie_gpu_weight_mirror_options){.abi_version=1,.struct_bytes=sizeof(lie_gpu_weight_mirror_options),
        .slots=slots,.generation=771,.mirror_budget=bytes};
}
static lie_gpu_weight_mirror_source source(const void *p) {
    lie_gpu_weight_mirror_source out={0};
    CHECK(lie_qwen_hc_up_panel_source_plan(LIE_GGUF_F16,LIE_GGUF_F16,10240,320,1,p,BYTES,771,&out));return out;
}
static lie_status pack(void *ctx,const lie_gpu_weight_mirror_source *s,void *mirror,void *stream,lie_error *e) {
    (void)e;fake *f=ctx;++f->packs;
    CHECK(s->layout==LIE_QWEN_HC_UP_PANEL_LAYOUT_V1&&s->mirror_bytes==BYTES&&s->alignment==16);
    CHECK(s->source&&mirror&&s->source!=mirror&&stream==(void *)(uintptr_t)32);
    if(f->unpublished)CHECK(!f->unpublished->mirror);
    lie_gpu_weight_mirror_info info;
    CHECK(lie_gpu_weight_mirror_inspect(f->owner,&info,NULL)==LIE_BACKEND_FAILED);
    return f->fail=='p'?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_gpu_weight_mirror_info inspect(lie_gpu_weight_mirror_owner *o) {
    lie_gpu_weight_mirror_info i;CHECK(lie_gpu_weight_mirror_inspect(o,&i,NULL)==LIE_OK);return i;
}
static void close_all(lie_gpu_weight_mirror_owner **o,lie_gpu_resources **r,fake *a,fake *b) {
    b->fail=0;b->unpublished=NULL;b->fail_release=0;
    CHECK(lie_gpu_weight_mirror_close(o,NULL)==LIE_OK&&!*o&&!b->live);
    CHECK(lie_gpu_resources_close(r,NULL)==LIE_OK&&!*r&&!a->live);
}
static void policies(void) {
    lie_qwen_hc_up_panel_mode m=LIE_QWEN_HC_UP_PANEL_RESIDENT_PANEL;
    CHECK(lie_qwen_hc_up_panel_mode_parse(NULL,&m,NULL)==LIE_OK&&m==LIE_QWEN_HC_UP_PANEL_DISABLED);
    CHECK(lie_qwen_hc_up_panel_mode_parse("prepared-native",&m,NULL)==LIE_OK&&m==LIE_QWEN_HC_UP_PANEL_RESIDENT_NATIVE);
    CHECK(lie_qwen_hc_up_panel_mode_parse("1",&m,NULL)==LIE_OK&&m==LIE_QWEN_HC_UP_PANEL_RESIDENT_PANEL);
    CHECK(lie_qwen_hc_up_panel_mode_parse("typo",&m,NULL)==LIE_INVALID&&m==LIE_QWEN_HC_UP_PANEL_RESIDENT_PANEL);
    const char *settings[]={NULL,"0","1","prepared-native","typo"};
    for(unsigned automatic=0;automatic<2;++automatic)for(unsigned i=0;i<5;++i) {
        CHECK(lie_qwen_hc_up_panel_mode_resolve(automatic,false,settings[i],&m,NULL)==LIE_OK);
        CHECK(m==(automatic?LIE_QWEN_HC_UP_PANEL_RESIDENT_PANEL:LIE_QWEN_HC_UP_PANEL_DISABLED));
    }
    CHECK(lie_qwen_hc_up_panel_mode_resolve(true,true,"prepared-native",&m,NULL)==LIE_OK&&m==LIE_QWEN_HC_UP_PANEL_RESIDENT_NATIVE);
    CHECK(lie_qwen_hc_up_panel_mode_resolve(false,true,"1",&m,NULL)==LIE_OK&&m==LIE_QWEN_HC_UP_PANEL_RESIDENT_PANEL);
    CHECK(lie_qwen_hc_up_panel_mode_resolve(true,true,"typo",&m,NULL)==LIE_INVALID&&m==LIE_QWEN_HC_UP_PANEL_RESIDENT_PANEL);
    CHECK(lie_qwen_hc_up_panel_mode_resolve(true,false,"1",NULL,NULL)==LIE_INVALID);
    const void *p=(void *)(uintptr_t)0x1000000000;
    lie_gpu_weight_mirror_source s=source(p),out=s;
    const uint32_t types[]={LIE_GGUF_F32,LIE_GGUF_BF16,LIE_GGUF_Q8_0,LIE_GGUF_Q2_K};
    for(size_t i=0;i<sizeof types/sizeof types[0];++i) {
        CHECK(!lie_qwen_hc_up_panel_source_plan(types[i],LIE_GGUF_F16,10240,320,1,p,BYTES,771,&out));
        CHECK(!lie_qwen_hc_up_panel_source_plan(LIE_GGUF_F16,types[i],10240,320,1,p,BYTES,771,&out));
        CHECK(!memcmp(&s,&out,sizeof s));
    }
    CHECK(!lie_qwen_hc_up_panel_source_plan(1,1,2560,320,1,p,BYTES,771,&out));
    CHECK(!lie_qwen_hc_up_panel_source_plan(1,1,10240,321,1,p,BYTES,771,&out));
    CHECK(!lie_qwen_hc_up_panel_source_plan(1,1,10240,320,2,p,BYTES,771,&out));
    CHECK(!lie_qwen_hc_up_panel_source_plan(1,1,10240,320,1,p,BYTES-1,771,&out));
    CHECK(!lie_qwen_hc_up_panel_source_plan(1,1,10240,320,1,(void *)(UINTPTR_MAX-15),BYTES,771,&out));
    CHECK(!lie_qwen_hc_up_panel_source_plan(1,1,10240,320,1,(void *)((uintptr_t)p+4),BYTES,771,&out));
    CHECK(!lie_qwen_hc_up_panel_source_plan(1,1,10240,320,1,p,BYTES,0,&out));
    lie_gpu_weight_mirror_memory memory={100*GIB,128*GIB,100*GIB,2*GIB,GIB,BYTES*96,8};
    lie_gpu_weight_mirror_budget budget={0};
    CHECK(lie_qwen_hc_up_panel_budget_make(&memory,96,&budget,NULL)==LIE_OK);
    CHECK(budget.mirror_bytes==629145600&&budget.future_session_bytes==16*GIB&&budget.deferred_scratch==GIB);
    CHECK(budget.reserve_bytes==128*GIB/10&&budget.available_bytes==100*GIB);
    lie_gpu_weight_mirror_budget saved=budget;
    for(unsigned i=0;i<7;++i) {
        lie_gpu_weight_mirror_memory bad=memory;
        switch(i){case 0:bad.host_total=0;break;case 1:bad.host_available=0;break;
          case 2:bad.device_free=GIB;break;case 3:bad.session_bytes=UINT64_MAX;break;
          case 4:bad.deferred_scratch=UINT64_MAX;break;case 5:bad.mirror_bytes--;break;
          default:bad.sessions=9;break;}
        CHECK(lie_qwen_hc_up_panel_budget_make(&bad,96,&budget,NULL)!=LIE_OK);
        CHECK(!memcmp(&saved,&budget,sizeof saved));
    }
    CHECK(lie_qwen_hc_up_panel_budget_make(&memory,97,&budget,NULL)==LIE_INVALID);
    CHECK(lie_qwen_hc_up_panel_budget_make(&memory,0,&budget,NULL)==LIE_INVALID);
}
static void full_model_lifetime(void) {
    fake a={.next=UINT64_C(0x1000000000)},b={.next=UINT64_C(0x8000000000)};
    lie_gpu_resources *parent=root(&a),*child=root(&b);
    lie_gpu_weight_mirror_owner *o=NULL;
    const lie_gpu_weight_mirror_options q=options(96,BYTES*96);
    const void *original[96];for(unsigned i=0;i<96;++i)original[(i*53)%96]=take(parent);
    CHECK(lie_gpu_weight_mirror_owner_open(parent,&child,&q,&o,NULL)==LIE_OK&&!child);
    b.owner=o;
    for(unsigned i=0;i<96;++i) {
        lie_gpu_weight_mirror_source s=source(original[i]);lie_gpu_weight_mirror_view v={0},again={0};
        b.unpublished=&v;
        CHECK(lie_gpu_weight_mirror_prepare(o,i,&s,pack,&b,&v,NULL)==LIE_OK);
        b.unpublished=NULL;
        CHECK(lie_gpu_weight_mirror_prepare(o,i,&s,pack,&b,&again,NULL)==LIE_OK&&again.mirror==v.mirror);
    }
    CHECK(b.packs==96&&b.drains==96&&b.allocations==96);
    CHECK(inspect(o).allocated_bytes==BYTES*96&&inspect(o).ready_bytes==BYTES*96&&inspect(o).reuse_hits==96);
    CHECK(lie_gpu_weight_mirror_seal(o,NULL)==LIE_OK);
    lie_gpu_weight_mirror_borrow loans[8]={{0}};
    for(unsigned i=0;i<8;++i)CHECK(lie_gpu_weight_mirror_acquire(o,&loans[i],NULL)==LIE_OK);
    CHECK(lie_gpu_weight_mirror_close(&o,NULL)==LIE_INVALID&&o);
    CHECK(lie_gpu_resources_close(&parent,NULL)==LIE_INVALID&&parent);
    for(unsigned i=0;i<96;++i)for(unsigned consumer=0;consumer<2;++consumer) {
        lie_gpu_weight_mirror_view v={0};
        CHECK(lie_qwen_hc_up_panel_lookup(o,&loans[i%8],i,original[i],2048,consumer,true,true,&v,NULL)==LIE_OK);
        CHECK(v.source==original[i]&&v.mirror&&v.mirror_bytes==BYTES);
        lie_gpu_weight_mirror_view found={0};
        CHECK(lie_qwen_hc_up_panel_lookup(o,&loans[i%8],UINT32_MAX,original[i],2048,consumer,true,true,&found,NULL)==LIE_OK);
        CHECK(found.mirror==v.mirror&&found.source==original[i]);
        lie_gpu_weight_mirror_view saved=v;
        CHECK(lie_qwen_hc_up_panel_lookup(o,&loans[i%8],i,original[i],1,consumer,true,true,&v,NULL)==LIE_UNSUPPORTED);
        CHECK(lie_qwen_hc_up_panel_lookup(o,&loans[i%8],i,original[i],2048,consumer,false,true,&v,NULL)==LIE_UNSUPPORTED);
        CHECK(lie_qwen_hc_up_panel_lookup(o,&loans[i%8],i,original[i],2048,consumer,true,false,&v,NULL)==LIE_UNSUPPORTED);
        CHECK(lie_qwen_hc_up_panel_lookup(o,&loans[i%8],i,original[i],2048,2,true,true,&v,NULL)==LIE_UNSUPPORTED);
        CHECK(!memcmp(&v,&saved,sizeof v));
    }
    CHECK(b.allocations==96&&b.packs==96&&b.drains==96);
    lie_gpu_weight_mirror_view missing={0};
    CHECK(lie_gpu_weight_mirror_find(o,&loans[0],(void *)(uintptr_t)16,&missing,NULL)==LIE_UNSUPPORTED&&!missing.mirror);
    CHECK(lie_gpu_weight_mirror_find(o,&loans[0],(void *)(uintptr_t)UINT64_C(0x9000000000),&missing,NULL)==LIE_UNSUPPORTED);
    CHECK(lie_gpu_weight_mirror_find(o,&loans[0],NULL,&missing,NULL)==LIE_INVALID);
    lie_gpu_weight_mirror_borrow stale=loans[0];
    for(unsigned i=0;i<8;++i)CHECK(lie_gpu_weight_mirror_drop(o,&loans[i],NULL)==LIE_OK);
    CHECK(lie_gpu_weight_mirror_drop(o,&stale,NULL)==LIE_INVALID);
    b.fail_release=b.releases+4;
    CHECK(lie_gpu_weight_mirror_close(&o,NULL)==LIE_BACKEND_FAILED&&b.live==93);
    CHECK(inspect(o).closing&&inspect(o).allocated_bytes==BYTES*93);
    CHECK(lie_gpu_resources_close(&parent,NULL)==LIE_INVALID);
    close_all(&o,&parent,&a,&b);
    CHECK(a.releases==96&&b.releases==97);
}
static void failures_and_rebinding(void) {
    const char faults[]={'a','p','d','o'};
    for(unsigned i=0;i<sizeof faults;++i) {
        fake a={.next=UINT64_C(0x1000000000)},b={.next=UINT64_C(0x8000000000)};
        lie_gpu_resources *parent=root(&a),*child=root(&b);
        lie_gpu_weight_mirror_source s=source(take(parent));
        lie_gpu_weight_mirror_owner *o=NULL;lie_gpu_weight_mirror_options q=options(2,BYTES);
        CHECK(lie_gpu_weight_mirror_owner_open(parent,&child,&q,&o,NULL)==LIE_OK);b.owner=o;
        lie_gpu_weight_mirror_view v={0};b.unpublished=&v;
        if(faults[i]=='o')b.next=(uintptr_t)s.source;else b.fail=faults[i];b.partial=true;
        CHECK(lie_gpu_weight_mirror_prepare(o,0,&s,pack,&b,&v,NULL)==LIE_BACKEND_FAILED&&!v.mirror);
        CHECK(inspect(o).failed&&inspect(o).ready_slots==0&&inspect(o).allocated_bytes==BYTES);
        CHECK(lie_gpu_weight_mirror_prepare(o,0,&s,pack,&b,&v,NULL)==LIE_BACKEND_FAILED);
        CHECK(lie_gpu_weight_mirror_seal(o,NULL)==LIE_BACKEND_FAILED);
        close_all(&o,&parent,&a,&b);
    }
    fake a={.next=UINT64_C(0x1000000000)},b={.next=UINT64_C(0x8000000000)};
    lie_gpu_resources *parent=root(&a),*child=root(&b);
    lie_gpu_weight_mirror_source s=source(take(parent));
    lie_gpu_weight_mirror_owner *o=NULL;lie_gpu_weight_mirror_options q=options(2,BYTES*2);
    CHECK(lie_gpu_weight_mirror_owner_open(parent,&child,&q,&o,NULL)==LIE_OK);b.owner=o;
    lie_gpu_weight_mirror_view v={0};
    CHECK(lie_gpu_weight_mirror_prepare(o,0,&s,pack,&b,&v,NULL)==LIE_OK);
    for(unsigned i=0;i<4;++i) {
        lie_gpu_weight_mirror_source bad=s;
        switch(i){case 0:bad.layout++;break;case 1:bad.alignment=32;break;
          case 2:bad.mirror_bytes--;break;default:bad.generation--;break;}
        CHECK(lie_gpu_weight_mirror_prepare(o,0,&bad,pack,&b,&v,NULL)==LIE_INVALID);
    }
    CHECK(lie_gpu_weight_mirror_prepare(o,1,&s,pack,&b,&v,NULL)==LIE_INVALID);
    CHECK(b.allocations==1&&b.packs==1&&b.drains==1);
    close_all(&o,&parent,&a,&b);
}
int main(void) {
    policies();full_model_lifetime();failures_and_rebinding();
    puts("CPU-only HC mirror type, budget, 96-slot/8-client lifetime and failure tests passed");
    return 0;
}
