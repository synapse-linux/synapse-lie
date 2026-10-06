/* SPDX-License-Identifier: MIT */
/* Synthetic byte storage and async lifetime fixtures only: no model forward. */
#include "lie/cache_storage.h"
#include <assert.h>
#include <inttypes.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
enum { ALLOC,ZERO,COPY,FENCE,POLL,DRAIN,FREE,NOPS };
typedef struct { void *data;uint64_t bytes;unsigned id; } allocation;
typedef struct { lie_cache_buffer dst,src;uint64_t bytes; } operation;
typedef struct {
    allocation live[512];unsigned live_count,next_id,calls[NOPS],fail[NOPS],ready;
    operation operations[256];unsigned issued,completed;
    unsigned trace[4096],trace_count;uint64_t trace_bytes[4096];
} backend;
static int reject(backend *b,unsigned kind) { assert(b->trace_count<4096);b->trace[b->trace_count++]=kind;return ++b->calls[kind]==b->fail[kind]; }
static allocation *find(backend *b,void *p) { for(unsigned i=0;i<b->live_count;++i)if(b->live[i].data==p)return &b->live[i];return NULL; }
static lie_status allocate(void *context,uint64_t bytes,void **out,lie_error *e) {
    (void)e;backend *b=context;assert(bytes && bytes<SIZE_MAX-15 && b->live_count<512);
    int fault=reject(b,ALLOC);b->trace_bytes[b->trace_count-1]=bytes;*out=aligned_alloc(16,((size_t)bytes+15)&~(size_t)15);assert(*out);memset(*out,0xa5,(size_t)bytes);
    b->live[b->live_count++]=(allocation){*out,bytes,++b->next_id};return fault?LIE_RESOURCE_LIMIT:LIE_OK;
}
static lie_status zero(void *context,lie_cache_buffer dst,lie_error *e) {
    (void)e;backend *b=context;assert(find(b,dst.data) && b->issued<256);int fault=reject(b,ZERO);b->trace_bytes[b->trace_count-1]=dst.bytes;if(fault)return LIE_BACKEND_FAILED;
    b->operations[b->issued++]=(operation){dst,{0},dst.bytes};return LIE_OK;
}
static lie_status copy(void *context,lie_cache_buffer dst,lie_cache_buffer src,uint64_t bytes,lie_error *e) {
    (void)e;backend *b=context;assert(find(b,dst.data) && find(b,src.data) && bytes<=dst.bytes && bytes<=src.bytes && b->issued<256);
    int fault=reject(b,COPY);b->trace_bytes[b->trace_count-1]=bytes;if(fault)return LIE_BACKEND_FAILED;
    b->operations[b->issued++]=(operation){dst,src,bytes};return LIE_OK;
}
static void complete(backend *b) {
    while(b->completed<b->issued) { operation *o=&b->operations[b->completed++];allocation *p=find(b,o->dst.data);assert(p);if(!o->bytes) { free(o->dst.data);*p=b->live[--b->live_count]; }else if(o->src.data) { assert(find(b,o->src.data));memcpy(o->dst.data,o->src.data,(size_t)o->bytes); }else memset(o->dst.data,0,(size_t)o->bytes); }
    b->ready=1;
}
static lie_status fence(void *context,lie_error *e) { (void)e;backend *b=context;if(reject(b,FENCE))return LIE_BACKEND_FAILED;b->ready=0;return LIE_OK; }
static lie_status poll(void *context,uint32_t *ready,lie_error *e) { (void)e;backend *b=context;if(reject(b,POLL))return LIE_BACKEND_FAILED;*ready=b->ready;return LIE_OK; }
static lie_status drain(void *context,lie_error *e) { (void)e;backend *b=context;if(reject(b,DRAIN))return LIE_BACKEND_FAILED;complete(b);return LIE_OK; }
static lie_status release(void *context,lie_cache_buffer span,lie_error *e) {
    (void)e;backend *b=context;assert(b->issued==b->completed);allocation *p=find(b,span.data);assert(p && p->bytes==span.bytes);
    int fault=reject(b,FREE);b->trace_bytes[b->trace_count-1]=span.bytes;if(fault)return LIE_BACKEND_FAILED;
    free(span.data);*p=b->live[--b->live_count];return LIE_OK;
}
static const lie_cache_storage_ops ops={1,sizeof(ops),allocate,zero,copy,fence,poll,drain,release};
static lie_status retire(void *context,lie_cache_buffer span,lie_error *e) {
    (void)e;backend *b=context;allocation *p=find(b,span.data);assert(p && p->bytes==span.bytes && b->issued<256);
    if(reject(b,FREE))return LIE_BACKEND_FAILED;
    b->trace_bytes[b->trace_count-1]=span.bytes;
    b->operations[b->issued++]=(operation){span,{0},0};return LIE_OK;
}
static const lie_cache_storage_ordered_ops ordered_ops={1,sizeof(ordered_ops),allocate,zero,copy,drain,retire};
/* CPython3.14 HOST witness retires KV planes K,KS,V,VS. Retirement is a
 * supplied policy, not a numerical/model assumption in the shared core. */
static lie_cache_plane planes[6]={{32,1,0,0},{32,1,0,2},{2,1,0,1},{2,1,0,3},{8,1,1,0},{8,4,2,0}};
static lie_cache_storage_options options(unsigned initial,unsigned limit,unsigned step,unsigned layers) {
    return (lie_cache_storage_options){1,sizeof(lie_cache_storage_options),layers,6,limit,initial,step,UINT64_MAX};
}
static lie_error error;
static void ok(lie_status r) { if(r!=LIE_OK)fprintf(stderr,"Cache storage: %s\n",error.message);assert(r==LIE_OK); }
static lie_cache_storage_status snapshot(lie_cache_storage *s) { lie_cache_storage_status z;ok(lie_cache_storage_snapshot(s,&z,&error));return z; }
static unsigned calls(backend *b) { unsigned n=0;for(unsigned i=0;i<NOPS;++i)n+=b->calls[i];return n; }
static void finish(lie_cache_storage *s,backend *b) {
    for(unsigned n=0;n<1000;++n) { uint32_t done=0;ok(lie_cache_storage_step(s,&done,&error));if(done)return;complete(b); }
    assert(!"Cache storage did not complete");
}
static void seed(lie_cache_storage *s,unsigned layers,unsigned keep) {
    for(unsigned l=0;l<layers;++l)for(unsigned p=0;p<6;++p) {
        lie_cache_buffer v;ok(lie_cache_storage_borrow(s,l,p,&v,&error));
        uint64_t n=planes[p].block_rows?((uint64_t)keep+planes[p].block_rows-1)/planes[p].block_rows*planes[p].element_bytes:0;
        assert(n<=v.bytes);for(uint64_t i=0;i<n;++i)((unsigned char *)v.data)[i]=(unsigned char)(17*l+29*p+7*i+3);
    }
}
static void data(lie_cache_storage *s,unsigned layers,unsigned keep) {
    for(unsigned l=0;l<layers;++l)for(unsigned p=0;p<6;++p) {
        lie_cache_buffer v;ok(lie_cache_storage_borrow(s,l,p,&v,&error));
        uint64_t prefix=planes[p].block_rows?((uint64_t)keep+planes[p].block_rows-1)/planes[p].block_rows*planes[p].element_bytes:0;
        for(uint64_t i=0;i<v.bytes;++i)assert(((unsigned char *)v.data)[i]==(i<prefix?(unsigned char)(17*l+29*p+7*i+3):0));
    }
}
static lie_cache_storage *create(backend *b,lie_cache_storage_options o) { lie_cache_storage *s=NULL;ok(lie_cache_storage_create(&o,planes,&ops,b,&s,&error));return s; }
static void submit(lie_cache_storage *s,backend *b) {
    for(unsigned n=0;n<100;++n) { uint32_t done=0;ok(lie_cache_storage_step(s,&done,&error));assert(!b->calls[FENCE] && !b->calls[POLL] && !b->calls[DRAIN]);if(done)return; }
    assert(!"Ordered cache storage did not submit");
}
static void ordered_lifecycle(void) {
    backend b={0};lie_cache_storage *s=NULL;
    lie_cache_storage_options o=options(256,32775,8192,2);
    ok(lie_cache_storage_create_ordered(&o,planes,&ordered_ops,&b,&s,&error));submit(s,&b);
    assert(snapshot(s).positions==256 && b.completed==0 && b.issued==12);
    complete(&b);data(s,2,0);seed(s,2,17);
    ok(lie_cache_storage_hold(s,&error));unsigned n=calls(&b);
    assert(lie_cache_storage_resize(s,8192,17,&error)==LIE_INVALID && lie_cache_storage_close(&s,&error)==LIE_INVALID && calls(&b)==n);
    ok(lie_cache_storage_release(s,&error));
    ok(lie_cache_storage_ensure(s,257,17,&error));submit(s,&b);
    assert(snapshot(s).positions==8192 && snapshot(s).version==1 && b.live_count==24 && b.completed==12 && b.calls[FREE]==12);
    /* The next resize is submitted before previous GPU work completes. Its
     * copies read only the preceding queue's new buffers, after their writes;
     * deferred old retirement executes after all its readers. */
    ok(lie_cache_storage_resize(s,17,17,&error));submit(s,&b);
    assert(snapshot(s).positions==17 && snapshot(s).version==2 && b.live_count==36 && b.completed==12);
    complete(&b);assert(b.live_count==12);data(s,2,17);
    n=calls(&b);ok(lie_cache_storage_ensure(s,17,17,&error));assert(calls(&b)==n && snapshot(s).version==2);
    ok(lie_cache_storage_resize(s,17,17,&error));submit(s,&b);
    assert(snapshot(s).version==3 && b.completed<b.issued);
    /* close must drain copies before retirement, then drain the queued frees. */
    b.fail[DRAIN]=2;assert(lie_cache_storage_close(&s,&error)==LIE_BACKEND_FAILED && s && b.live_count==12 && b.completed<b.issued);
    b.fail[DRAIN]=0;ok(lie_cache_storage_close(&s,&error));assert(!s && !b.live_count && b.completed==b.issued);
}
static void ordered_failures(void) {
    unsigned cases=0;
    for(unsigned mode=0;mode<2;++mode)for(unsigned kind=ALLOC;kind<=FREE;++kind) {
        if(kind==FENCE || kind==POLL || kind==DRAIN || (!mode && (kind==COPY || kind==FREE)))continue;
        for(unsigned at=1;at<=12;++at) {
            backend b={0};lie_cache_storage *s=NULL;lie_cache_storage_options o=options(4,64,8,2);
            ok(lie_cache_storage_create_ordered(&o,planes,&ordered_ops,&b,&s,&error));
            if(mode) { submit(s,&b);complete(&b);seed(s,2,3);memset(b.calls,0,sizeof(b.calls));ok(lie_cache_storage_resize(s,16,3,&error)); }
            b.fail[kind]=at;int failed=0;
            for(unsigned step=0;step<100;++step) { uint32_t done=0;lie_status r=lie_cache_storage_step(s,&done,&error);if(r!=LIE_OK) { assert(r==LIE_BACKEND_FAILED);failed=1;break; }assert(!done); }
            assert(failed && snapshot(s).phase==LIE_CACHE_STORAGE_FAILED && !snapshot(s).version && snapshot(s).positions==(mode?4u:0u));
            b.fail[kind]=0;ok(lie_cache_storage_close(&s,&error));assert(!s && !b.live_count && b.completed==b.issued);++cases;
        }
    }
    backend b={0};lie_cache_storage *s=NULL;lie_cache_storage_options o=options(4,64,8,2);
    lie_cache_storage_ordered_ops invalid=ordered_ops;invalid.retire=NULL;
    assert(lie_cache_storage_create_ordered(&o,planes,&invalid,&b,&s,&error)==LIE_INVALID && !s && !calls(&b));
    ok(lie_cache_storage_create_ordered(&o,planes,&ordered_ops,&b,&s,&error));
    uint32_t done=0;ok(lie_cache_storage_step(s,&done,&error));ok(lie_cache_storage_cancel(s,&error));
    b.fail[FREE]=2;assert(lie_cache_storage_close(&s,&error)==LIE_BACKEND_FAILED && s);
    b.fail[FREE]=0;ok(lie_cache_storage_close(&s,&error));assert(!s && !b.live_count && b.completed==b.issued);
    printf("Synthetic ordered cache storage: %u queued allocation/copy/retirement failures passed\n",cases);
}
static void lifecycle(void) {
    backend b={0};lie_cache_storage_options o=options(256,32775,8192,2);lie_cache_storage *s=create(&b,o);
    assert(!calls(&b));lie_cache_buffer v={0};assert(lie_cache_storage_borrow(s,0,0,&v,&error)==LIE_INVALID && !v.data);
    uint32_t done=1;ok(lie_cache_storage_step(s,&done,&error));assert(!done && b.calls[ALLOC]==4 && b.calls[ZERO]==4 && b.calls[FENCE]==1);
    ok(lie_cache_storage_step(s,&done,&error));assert(!done && b.calls[FREE]==0 && snapshot(s).positions==0 && snapshot(s).version==0);
    assert(lie_cache_storage_close(&s,&error)==LIE_INVALID && s);finish(s,&b);data(s,2,0);
    lie_cache_storage_status before=snapshot(s);assert(before.positions==256 && !before.version && before.phase==LIE_CACHE_STORAGE_READY);
    seed(s,2,17);ok(lie_cache_storage_hold(s,&error));unsigned n=calls(&b);
    assert(lie_cache_storage_resize(s,8192,17,&error)==LIE_INVALID && lie_cache_storage_close(&s,&error)==LIE_INVALID && calls(&b)==n);
    ok(lie_cache_storage_release(s,&error));ok(lie_cache_storage_ensure(s,256,17,&error));assert(snapshot(s).version==0 && calls(&b)==n);
    ok(lie_cache_storage_ensure(s,257,17,&error));assert(snapshot(s).positions==256 && snapshot(s).target==8192);
    assert(lie_cache_storage_borrow(s,0,0,&v,&error)==LIE_INVALID);finish(s,&b);data(s,2,17);
    before=snapshot(s);assert(before.positions==8192 && before.version==1 && before.observed_peak_bytes<=before.admitted_peak_bytes);
    n=calls(&b);assert(lie_cache_storage_resize(s,16,17,&error)==LIE_INVALID && calls(&b)==n && snapshot(s).positions==8192);
    assert(lie_cache_storage_ensure(s,32776,17,&error)==LIE_RESOURCE_LIMIT && calls(&b)==n);
    ok(lie_cache_storage_resize(s,17,17,&error));finish(s,&b);data(s,2,17);assert(snapshot(s).positions==17 && snapshot(s).version==2);
    ok(lie_cache_storage_resize(s,17,17,&error));finish(s,&b);data(s,2,17);assert(snapshot(s).version==3);
    ok(lie_cache_storage_resize(s,0,0,&error));finish(s,&b);assert(snapshot(s).live_bytes==0 && snapshot(s).version==4);
    ok(lie_cache_storage_close(&s,&error));assert(!s && !b.live_count);
}
static void *foreign(void *p) { lie_cache_storage *s=p;lie_cache_storage_status z;assert(lie_cache_storage_snapshot(s,&z,NULL)==LIE_WRONG_OWNER);assert(lie_cache_storage_close(&s,NULL)==LIE_WRONG_OWNER);return NULL; }
static void failures(void) {
    unsigned cases=0;
    for(unsigned mode=0;mode<2;++mode)for(unsigned kind=ALLOC;kind<=FREE;++kind) {
        if(kind==DRAIN || (mode==0 && (kind==COPY || kind==FREE)))continue;
        unsigned total=kind==ALLOC || kind==ZERO || kind==COPY || kind==FREE?12:6;
        for(unsigned at=1;at<=total;++at) {
            backend b={0};lie_cache_storage *s=create(&b,options(4,64,8,2));
            if(mode) { finish(s,&b);seed(s,2,3);memset(b.calls,0,sizeof(b.calls));b.trace_count=0;b.issued=b.completed=0;ok(lie_cache_storage_resize(s,16,3,&error)); }
            b.fail[kind]=at;int failed=0;
            for(unsigned n=0;n<1000;++n) { uint32_t done=0;lie_status r=lie_cache_storage_step(s,&done,&error);if(r!=LIE_OK) { assert(r==LIE_BACKEND_FAILED);failed=1;break; }assert(!done);complete(&b); }
            assert(failed && snapshot(s).phase==LIE_CACHE_STORAGE_FAILED && snapshot(s).version==0 && snapshot(s).positions==(mode?4u:0u));
            b.fail[kind]=0;ok(lie_cache_storage_close(&s,&error));assert(!s && !b.live_count);++cases;
        }
    }
    backend b={0};lie_cache_storage *s=create(&b,options(4,64,8,2));finish(s,&b);
    pthread_t thread;unsigned n=calls(&b);assert(!pthread_create(&thread,NULL,foreign,s) && !pthread_join(thread,NULL) && calls(&b)==n);
    ok(lie_cache_storage_resize(s,16,0,&error));uint32_t done;ok(lie_cache_storage_step(s,&done,&error));ok(lie_cache_storage_cancel(s,&error));
    b.fail[DRAIN]=b.calls[DRAIN]+1;assert(lie_cache_storage_close(&s,&error)==LIE_BACKEND_FAILED && s && b.live_count);
    b.fail[DRAIN]=0;b.fail[FREE]=b.calls[FREE]+2;assert(lie_cache_storage_close(&s,&error)==LIE_BACKEND_FAILED && s && b.live_count);
    b.fail[FREE]=0;ok(lie_cache_storage_close(&s,&error));assert(!s && !b.live_count);
    printf("Synthetic cache storage: %u allocation/copy/fence/poll/free failure controls passed\n",cases);
}
static void plans(void) {
    lie_cache_storage_options o=options(256,262151,8192,12);lie_cache_storage_plan z;
    ok(lie_cache_storage_growth(&o,planes,256,131079,0,&z,&error));assert(z.target_positions==139264 && z.admitted_peak_bytes==z.target_bytes+z.layer_bytes);
    ok(lie_cache_storage_growth(&o,planes,256,262150,0,&z,&error));assert(z.target_positions==262151);
    lie_cache_storage_plan sentinel=z;assert(lie_cache_storage_layout(&o,planes,17,16,17,&z,&error)==LIE_INVALID && !memcmp(&z,&sentinel,sizeof(z)));
    lie_cache_plane invalid[6];memcpy(invalid,planes,sizeof(invalid));invalid[1].retire_rank=0;
    assert(lie_cache_storage_layout(&o,invalid,17,17,17,&z,&error)==LIE_INVALID && !memcmp(&z,&sentinel,sizeof(z)));
    invalid[1].retire_rank=4;
    assert(lie_cache_storage_layout(&o,invalid,17,17,17,&z,&error)==LIE_INVALID && !memcmp(&z,&sentinel,sizeof(z)));
    o.layers=4096;o.limit=UINT32_MAX;lie_cache_plane huge[6];for(unsigned i=0;i<6;++i)huge[i]=(lie_cache_plane){UINT32_MAX,1,0,i};
    assert(lie_cache_storage_layout(&o,huge,0,UINT32_MAX,0,&z,&error)==LIE_RESOURCE_LIMIT && !memcmp(&z,&sentinel,sizeof(z)));
    backend b={0};o=options(256,262151,8192,2);o.budget_bytes=1;lie_cache_storage *s=NULL;
    assert(lie_cache_storage_create(&o,planes,&ops,&b,&s,&error)==LIE_RESOURCE_LIMIT && !s && !calls(&b));
    o=options(256,32775,8192,2);ok(lie_cache_storage_layout(&o,planes,256,256,0,&z,&error));o.budget_bytes=z.target_bytes;
    s=create(&b,o);finish(s,&b);unsigned n=calls(&b);assert(lie_cache_storage_ensure(s,257,0,&error)==LIE_RESOURCE_LIMIT && snapshot(s).positions==256 && calls(&b)==n);
    ok(lie_cache_storage_close(&s,&error));assert(!b.live_count);
}
static int oracle(int argc,char **argv) {
    assert(argc==10 && (!strcmp(argv[1],"--oracle") || !strcmp(argv[1],"--oracle-resize") || !strcmp(argv[1],"--oracle-head") || !strcmp(argv[1],"--oracle-head-resize")) && (!strcmp(argv[2],"kv8") || !strcmp(argv[2],"bf16")));
    if(!strcmp(argv[2],"bf16")) { planes[0].element_bytes=planes[1].element_bytes=64;planes[2].block_rows=planes[3].block_rows=0; }
    unsigned initial=(unsigned)strtoul(argv[3],NULL,10),limit=(unsigned)strtoul(argv[4],NULL,10),keep=(unsigned)strtoul(argv[5],NULL,10),needed=(unsigned)strtoul(argv[6],NULL,10),step=(unsigned)strtoul(argv[7],NULL,10),layers=(unsigned)strtoul(argv[8],NULL,10);
    unsigned base=layers,head=!strncmp(argv[1],"--oracle-head",13),resize=strstr(argv[1],"resize")!=NULL;
    assert(layers<4096);layers+=head;
    backend b={0};lie_cache_storage *s=NULL;lie_cache_storage_options o=options(initial,limit,step,layers);
    if(head) { uint32_t parts[2]={base,1};ok(lie_cache_storage_create_ordered_partitioned(&o,planes,parts,2,&ordered_ops,&b,&s,&error)); }
    else s=create(&b,o);
    finish(s,&b);complete(&b);seed(s,layers,keep);
    unsigned begin=b.trace_count;
    if(head) {
        uint32_t frontiers[4096];for(unsigned l=0;l<base;++l)frontiers[l]=keep;frontiers[base]=0;
        ok(resize?lie_cache_storage_resize_layers(s,needed,frontiers,layers,&error):lie_cache_storage_ensure_layers(s,needed,frontiers,layers,&error));
    } else ok(resize?lie_cache_storage_resize(s,needed,keep,&error):lie_cache_storage_ensure(s,needed,keep,&error));
    finish(s,&b);complete(&b);
    if(head && (resize || needed>(initial<limit?initial:limit))) {
        data(s,base,keep);
        for(unsigned p=0;p<6;++p) { lie_cache_buffer v;ok(lie_cache_storage_borrow(s,base,p,&v,&error));for(uint64_t i=0;i<v.bytes;++i)assert(!((unsigned char*)v.data)[i]); }
    } else data(s,layers,keep);
    FILE *f=fopen(argv[9],"wbx");assert(f);
    for(unsigned l=0;l<layers;++l)for(unsigned p=0;p<6;++p) { lie_cache_buffer v;ok(lie_cache_storage_borrow(s,l,p,&v,&error));if(v.bytes)assert(fwrite(v.data,1,(size_t)v.bytes,f)==v.bytes); }
    assert(!fclose(f));lie_cache_storage_status z=snapshot(s);
    printf("{\"positions\":%u,\"version\":%" PRIu64 ",\"live_bytes\":%" PRIu64 ",\"observed_peak_bytes\":%" PRIu64 ",\"operations\":[",z.positions,z.version,z.live_bytes,z.observed_peak_bytes);
    int comma=0;for(unsigned i=begin;i<b.trace_count;++i)if(b.trace[i]==ALLOC || b.trace[i]==ZERO || b.trace[i]==COPY || b.trace[i]==FREE) { printf("%s[%u,%" PRIu64 "]",comma?",":"",b.trace[i],b.trace_bytes[i]);comma=1; }
    printf("],\"initial_operations\":[");comma=0;
    for(unsigned i=0;i<begin;++i)if(b.trace[i]==ALLOC || b.trace[i]==ZERO) { printf("%s[%u,%" PRIu64 "]",comma?",":"",b.trace[i],b.trace_bytes[i]);comma=1; }
    puts("]}");
    ok(lie_cache_storage_close(&s,&error));assert(!b.live_count);return 0;
}
static void partitioned_frontiers(void) {
    backend b={0};lie_cache_storage *s=NULL;lie_cache_storage_options o=options(4,64,8,3);
    uint32_t bad[2]={0,3};
    assert(lie_cache_storage_create_ordered_partitioned(&o,planes,bad,2,&ordered_ops,&b,&s,&error)==LIE_INVALID && !s && !calls(&b));
    bad[0]=2;bad[1]=2;
    assert(lie_cache_storage_create_ordered_partitioned(&o,planes,bad,2,&ordered_ops,&b,&s,&error)==LIE_INVALID && !s && !calls(&b));
    assert(lie_cache_storage_create_ordered_partitioned(&o,planes,bad,1,&ordered_ops,&b,&s,&error)==LIE_INVALID && !s && !calls(&b));
    uint32_t parts[2]={2,1};
    ok(lie_cache_storage_create_ordered_partitioned(&o,planes,parts,2,&ordered_ops,&b,&s,&error));
    parts[0]=parts[1]=UINT32_MAX; /* Input loan has already ended. */
    submit(s,&b);complete(&b);
    const unsigned ids[3][6]={{1,2,3,4,9,11},{5,6,7,8,10,12},{13,14,15,16,17,18}};
    for(unsigned l=0;l<3;++l)for(unsigned p=0;p<6;++p) {
        lie_cache_buffer v;ok(lie_cache_storage_borrow(s,l,p,&v,&error));assert(find(&b,v.data)->id==ids[l][p]);
    }
    seed(s,3,3);unsigned n=calls(&b);lie_cache_storage_status before=snapshot(s);
    uint32_t keep[3]={3,1,0};
    assert(lie_cache_storage_ensure_layers(s,5,keep,2,&error)==LIE_INVALID && calls(&b)==n);
    assert(lie_cache_storage_resize_layers(s,8,NULL,3,&error)==LIE_INVALID && calls(&b)==n);
    assert(lie_cache_storage_resize_layers(s,2,keep,3,&error)==LIE_INVALID && calls(&b)==n);
    uint32_t overflow[3]={3,1,UINT32_MAX};
    assert(lie_cache_storage_ensure_layers(s,5,overflow,3,&error)==LIE_INVALID && calls(&b)==n);
    lie_cache_storage_status after=snapshot(s);assert(!memcmp(&before,&after,sizeof(before)));
    ok(lie_cache_storage_hold(s,&error));assert(lie_cache_storage_ensure_layers(s,4,keep,3,&error)==LIE_INVALID && calls(&b)==n);ok(lie_cache_storage_release(s,&error));
    unsigned copies=b.calls[COPY];ok(lie_cache_storage_ensure_layers(s,5,keep,3,&error));
    memset(keep,0xff,sizeof(keep));submit(s,&b);complete(&b);
    assert(snapshot(s).positions==8 && snapshot(s).keep==3 && b.calls[COPY]==copies+12);
    const unsigned kept[3]={3,1,0};
    for(unsigned l=0;l<3;++l)for(unsigned p=0;p<6;++p) {
        lie_cache_buffer v;ok(lie_cache_storage_borrow(s,l,p,&v,&error));
        uint64_t prefix=((uint64_t)kept[l]+planes[p].block_rows-1)/planes[p].block_rows*planes[p].element_bytes;
        for(uint64_t i=0;i<v.bytes;++i)assert(((unsigned char*)v.data)[i]==(i<prefix?(unsigned char)(17*l+29*p+7*i+3):0));
    }
    uint32_t empty[3]={0};before=snapshot(s);n=calls(&b);
    ok(lie_cache_storage_ensure_layers(s,8,empty,3,&error));after=snapshot(s);assert(!memcmp(&before,&after,sizeof(before)) && calls(&b)==n);
    ok(lie_cache_storage_close(&s,&error));assert(!b.live_count);
    /* A failure in the auxiliary partition retains the entire partial owner. */
    b=(backend){0};parts[0]=2;parts[1]=1;
    ok(lie_cache_storage_create_ordered_partitioned(&o,planes,parts,2,&ordered_ops,&b,&s,&error));b.fail[ALLOC]=13;
    for(unsigned i=0;i<100;++i) { uint32_t done=0;lie_status r=lie_cache_storage_step(s,&done,&error);if(r!=LIE_OK)break;assert(!done); }
    assert(snapshot(s).phase==LIE_CACHE_STORAGE_FAILED && b.calls[ALLOC]==13);
    b.fail[ALLOC]=0;ok(lie_cache_storage_close(&s,&error));assert(!b.live_count);
    b=(backend){0};ok(lie_cache_storage_create_ordered_partitioned(&o,planes,parts,2,&ordered_ops,&b,&s,&error));submit(s,&b);complete(&b);seed(s,3,3);
    keep[0]=keep[1]=3;keep[2]=0;ok(lie_cache_storage_ensure_layers(s,5,keep,3,&error));b.fail[ALLOC]=b.calls[ALLOC]+13;
    for(unsigned i=0;i<100;++i) { uint32_t done=0;lie_status r=lie_cache_storage_step(s,&done,&error);if(r!=LIE_OK)break;assert(!done); }
    assert(snapshot(s).phase==LIE_CACHE_STORAGE_FAILED && snapshot(s).positions==4 && !snapshot(s).version);
    b.fail[ALLOC]=0;ok(lie_cache_storage_close(&s,&error));assert(!b.live_count);
    puts("Partitioned ordered initialization, independent copied frontiers and auxiliary failure retirement: PASS (HOST BYTE FIXTURE ONLY)");
}
int main(int argc,char **argv) { if(argc>1)return oracle(argc,argv);plans();lifecycle();failures();ordered_lifecycle();ordered_failures();partitioned_frontiers();return 0; }
