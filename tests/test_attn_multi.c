/* SPDX-License-Identifier: MIT */
/* HOST metadata and submission ownership only; no device/model arithmetic. */
#include "attn_block_fixture.h"
#include "../src/cuda_attn_multi_internal.h"
#include <stdio.h>
#include <string.h>

typedef struct {
    lie_cuda_attn_multi_args a;
    lie_row_tables_segment segments[3];
    lie_row_pointer_loan loans[3][12];
    lie_cuda_span positions[3];
} fixture;
static uintptr_t next=UINT64_C(0x100000000);
static lie_cuda_span alloc(size_t n) {
    if(!n)return (lie_cuda_span){0};
    uintptr_t p=next;next+=(n+255)/256*256+256;
    return (lie_cuda_span){(void*)p,n};
}
static lie_row_tables_span host(void *p,size_t n) { return (lie_row_tables_span){p,n}; }
static void init(fixture *f,unsigned bits,unsigned cap) {
    memset(f,0,sizeof(*f));
    lie_cuda_attn_block_args b=lie_test_attn_block_make(6,cap,0,bits,0,(void*)1,alloc);
    f->a=(lie_cuda_attn_multi_args){.abi_version=1,.struct_bytes=sizeof(f->a),.layer=1,
        .tables={1,sizeof(lie_row_tables_args),3,2,6,0,16,host(f->segments,sizeof(f->segments))},
        .positions=host(f->positions,sizeof(f->positions)),.prep=b.prep,.index=b.index,.selection=b.selection,.attention=b.attention};
    f->a.index.pool_status=alloc(12);
    lie_cuda_span *all[45];lie_test_attn_block_spans(&b,all);
    const lie_cuda_span cache[]={*all[9],*all[10],*all[11],*all[12],*all[14],*all[16]};
    unsigned lengths[]={1,3,2},first[]={0,cap>2048?2049:21,cap-3};
    for(unsigned s=0;s<3;++s) {
        f->positions[s]=s?alloc(4):b.prep.position;
        f->segments[s]=(lie_row_tables_segment){first[s],lengths[s],host(f->loans[s],sizeof(f->loans[s])),{0}};
        for(unsigned li=0;li<2;++li)for(unsigned k=0;k<6;++k) {
            lie_cuda_span p=li==1 && !s?cache[k]:alloc(cache[k].bytes);
            f->loans[s][li*6+k]=(lie_row_pointer_loan){(uintptr_t)p.data,p.bytes};
        }
    }
    lie_row_tables_info z;assert(lie_row_tables_layout(&f->a.tables,&z,NULL)==LIE_OK);
    f->a.device_ints=alloc(z.i32_bytes);f->a.device_pointers=alloc(z.i64_bytes);
    assert(lie_cuda_attn_multi_validate(&f->a,NULL)==LIE_OK);
}
static unsigned calls,fail_at,expected[12],expected_n,sparse_stream;
static const fixture *active;
static lie_status step(unsigned kind) {
    assert(calls<expected_n && expected[calls]==kind);++calls;
    return calls==fail_at?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_cuda_attn_prep_multi_enqueue(const lie_cuda_attn_multi_args *a,lie_cuda_span g,lie_error *e) {
    (void)e;assert(active && a->prep.rows==6 && a->tables.streams==3);
    assert(g.bytes==0 || g.bytes>=4);sparse_stream=1;return step(1);
}
lie_status lie_cuda_qsa_pool_multi_enqueue(const lie_cuda_attn_multi_args *a,lie_error *e) {
    (void)e;assert(a->index.pool_status.bytes==12);return step(2);
}
lie_status lie_cuda_qsa_rows_guarded_enqueue(const lie_cuda_qsa_score_args *q,lie_cuda_span g,lie_error *e) {
    assert(active && sparse_stream<3);const fixture *f=active;unsigned s=sparse_stream,at=s==1?1:4;
    assert(lie_cuda_qsa_score_guard_validate(q,g,e)==LIE_OK);
    assert(q->context==f->segments[s].first+f->segments[s].rows && q->rows==f->segments[s].rows);
    assert(q->position.data==f->positions[s].data && g.data==f->a.prep.status.data);
    assert(q->queries.data==(char*)f->a.prep.iq.data+(size_t)at*1024);
    assert(q->scores.data==(char*)f->a.index.scores.data+(size_t)at*((q->capacity+3)/4)*4);
    assert(q->keys.data==(void*)(uintptr_t)f->loans[s][10].address);
    assert(q->pooled.data==(void*)(uintptr_t)f->loans[s][11].address);
    assert(q->pool_status.data==(char*)f->a.index.pool_status.data+s*4);return step(3);
}
lie_status lie_cuda_qsa_select_guarded_enqueue(const lie_cuda_qsa_select_args *k,lie_cuda_span p,lie_cuda_span r,lie_error *e) {
    assert(active && sparse_stream<3);unsigned s=sparse_stream++,at=s==1?1:4;
    assert(lie_cuda_qsa_select_guard_validate(k,p,r,e)==LIE_OK);
    assert(k->position.data==active->positions[s].data && k->context==active->segments[s].first+k->rows);
    assert(k->ids.data==(char*)active->a.selection.ids.data+(size_t)at*2052*4);return step(4);
}
lie_status lie_cuda_attention_multi_enqueue(const lie_cuda_attn_multi_args *a,lie_error *e) {
    (void)e;assert(a->attention.rows==6);return step(5);
}
static void run(fixture *f,unsigned cap) {
    active=f;expected_n=0;expected[expected_n++]=1;expected[expected_n++]=2;
    if(cap>2048) { expected[expected_n++]=3;expected[expected_n++]=4;expected[expected_n++]=3;expected[expected_n++]=4; }
    expected[expected_n++]=5;calls=fail_at=0;
    fixture before;memcpy(&before,f,sizeof(before));
    assert(lie_cuda_attn_multi_enqueue(&f->a,NULL)==LIE_OK && calls==expected_n);
    assert(!memcmp(&before,f,sizeof(before)));
    lie_cuda_span g=alloc(4);calls=0;
    assert(lie_cuda_attn_multi_guard_enqueue(&f->a,g,NULL)==LIE_OK && calls==expected_n);
    for(unsigned stop=1;stop<=expected_n;++stop) {
        calls=0;fail_at=stop;assert(lie_cuda_attn_multi_guard_enqueue(&f->a,g,NULL)==LIE_BACKEND_FAILED && calls==stop);
        assert(!memcmp(&before,f,sizeof(before)));
    }
    fail_at=0;active=NULL;
}
static void refused(fixture *f) {
    fixture before;memcpy(&before,f,sizeof(before));calls=0;lie_error e={0};
    assert(lie_cuda_attn_multi_enqueue(&f->a,&e)==LIE_INVALID && !calls && e.message[0]);
    assert(!memcmp(&before,f,sizeof(before)));
}
int main(void) {
    fixture f;
    for(unsigned bits=0;bits<=8;bits+=8)for(unsigned cap=1024;cap<=8192;cap*=2) { init(&f,bits,cap);run(&f,cap); }
#define REJECT(change) do {init(&f,8,8192);change; \
    if(lie_cuda_attn_multi_validate(&f.a,NULL)!=LIE_INVALID) { \
        fprintf(stderr,"Invalid descriptor admitted at fixture line %u\n",(unsigned)__LINE__);assert(0); \
    } refused(&f);}while(0)
    REJECT(f.a.abi_version=0);REJECT(f.a.struct_bytes--);REJECT(f.a.layer=2);
    REJECT(f.a.tables.pointer_alignment=4);REJECT(f.a.tables.pointer_fields=5);
    REJECT(f.a.positions.bytes--);REJECT(f.a.positions.data=NULL);REJECT(f.positions[2].bytes=3);
    REJECT(f.positions[2].data=f.positions[0].data);
    REJECT(f.a.device_ints.bytes--);REJECT(f.a.device_pointers.bytes--);
    REJECT(f.a.index.pool_status.bytes=8);REJECT(f.a.index.epsilon*=2);REJECT(f.a.attention.stream=(void*)2);
    REJECT(f.a.selection.position=alloc(4));REJECT(f.a.prep.context--);
    REJECT(f.loans[2][11].bytes--);REJECT(f.loans[2][6].address=0);
    REJECT(f.loans[2][11].address=f.loans[1][6].address);
    REJECT(f.loans[2][5].address=f.loans[1][6].address+f.loans[1][6].bytes-16);
    REJECT(f.loans[2][11].address=(uintptr_t)f.a.index.pool_status.data);
    REJECT(f.loans[2][0].address=(uintptr_t)&f.a);REJECT(f.positions[2].data=&f.a);
    init(&f,8,8192);calls=0;
    lie_cuda_span tail={(char*)f.a.index.pool_status.data+8,4};
    assert(lie_cuda_attn_multi_guard_enqueue(&f.a,tail,NULL)==LIE_INVALID && !calls);
    assert(lie_cuda_attn_multi_guard_enqueue(&f.a,(lie_cuda_span){0},NULL)==LIE_INVALID && !calls);
    /* Verify original compact partial strides for small capacities as well. */
    for(unsigned cap=128;cap<=8192;cap*=2) {
        init(&f,0,cap);lie_cuda_attn_prep_args p;lie_cuda_qsa_score_args q;lie_cuda_qsa_select_args k;lie_cuda_attention_args t;
        lie_cuda_attn_multi_views(&f.a,2,&p,&q,&k,&t);
        unsigned nch=((cap<2051?cap:2051)+511)/512;
        assert(t.partial_o.data==(char*)f.a.attention.partial_o.data+4u*nch*6144u*4u);
        assert(t.partial_o.bytes==2u*nch*6144u*4u);
    }
    puts("multi attention HOST contracts and submission order: PASS (no CUDA/model inference)");return 0;
}
