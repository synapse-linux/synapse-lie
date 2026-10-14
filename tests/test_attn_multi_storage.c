/* SPDX-License-Identifier: MIT */
/* Synthetic HOST loans and stage-order/failure controls, no model arithmetic. */
#include "attn_block_fixture.h"
#include "../src/cuda_attn_multi_internal.h"
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

typedef struct {
    lie_cuda_attn_multi_storage storage;
    lie_cuda_attn_multi_args a;
    uint32_t capacities[3];
    lie_row_tables_segment segments[3];
    lie_row_pointer_loan loans[3][12];
    lie_cuda_span positions[3];
} fixture;
static uintptr_t next=UINT64_C(0x100000000);
static lie_cuda_span alloc(size_t bytes) {
    if(!bytes)return (lie_cuda_span){0};
    uintptr_t at=next;next+=(bytes+255)/256*256+256;return (lie_cuda_span){(void*)at,bytes};
}
static lie_row_tables_span host(void *p,size_t n) { return (lie_row_tables_span){p,n}; }
static lie_cuda_span loan(lie_row_pointer_loan p) { return (lie_cuda_span){(void*)(uintptr_t)p.address,p.bytes}; }
static void init(fixture *f,uint32_t bits,uint32_t fixed,uint32_t rotation) {
    memset(f,0,sizeof(*f));lie_cuda_attn_block_args b=lie_test_attn_block_make(6,fixed,0,bits,0,(void*)1,alloc);
    lie_cuda_span *all[45];lie_test_attn_block_spans(&b,all);
    assert(all[18]->bytes==UINT64_C(6)*((fixed+3)/4)*4);
    f->a=(lie_cuda_attn_multi_args){.abi_version=1,.struct_bytes=sizeof(f->a),.layer=1,
        .tables={1,sizeof(lie_row_tables_args),3,2,6,0,16,host(f->segments,sizeof(f->segments))},
        .positions=host(f->positions,sizeof(f->positions)),.prep=b.prep,.index=b.index,.selection=b.selection,.attention=b.attention};
    f->a.index.pool_status=alloc(12);
    if(fixed<=2048)f->a.index.scores=f->a.selection.scores=(lie_cuda_span){0};
    uint64_t nch=((fixed<2051?fixed:2051)+511)/512;
    f->a.attention.partial_o=alloc((size_t)(UINT64_C(6)*nch*6144*4));
    f->a.attention.partial_m=alloc((size_t)(UINT64_C(6)*nch*24*4));
    f->a.attention.partial_l=alloc((size_t)(UINT64_C(6)*nch*24*4));
    const uint32_t caps[]={fixed<256?fixed:256,fixed<8192?fixed:8192,fixed};
    const uint32_t lengths[]={1,3,2};
    for(uint32_t s=0;s<3;++s) {
        uint32_t c=f->capacities[s]=caps[(s+rotation)%3];
        uint32_t first=s==0?0:s==1?(c>2048?2049:21):c-3;
        f->positions[s]=s?alloc(4):b.prep.position;
        f->segments[s]=(lie_row_tables_segment){first,lengths[s],host(f->loans[s],sizeof(f->loans[s])),{0}};
        const uint64_t bytes[]={(uint64_t)c*512*(bits?1:2),(uint64_t)c*512*(bits?1:2),bits?(uint64_t)c*32:0,bits?(uint64_t)c*32:0,
            (uint64_t)c*256,(uint64_t)((c+3)/4)*256};
        for(uint32_t layer=0;layer<2;++layer)for(uint32_t field=0;field<6;++field) {
            lie_cuda_span p=alloc((size_t)bytes[field]);f->loans[s][layer*6+field]=(lie_row_pointer_loan){(uintptr_t)p.data,p.bytes};
        }
    }
    f->a.prep.k=f->a.attention.k=loan(f->loans[0][6]);f->a.prep.v=f->a.attention.v=loan(f->loans[0][7]);
    f->a.prep.k_scales=f->a.attention.k_scales=loan(f->loans[0][8]);f->a.prep.v_scales=f->a.attention.v_scales=loan(f->loans[0][9]);
    f->a.prep.index_keys=f->a.index.keys=loan(f->loans[0][10]);f->a.index.pooled=loan(f->loans[0][11]);
    lie_row_tables_info z;assert(lie_row_tables_layout(&f->a.tables,&z,NULL)==LIE_OK);
    f->a.device_ints=alloc((size_t)z.i32_bytes);f->a.device_pointers=alloc((size_t)z.i64_bytes);
    f->storage=(lie_cuda_attn_multi_storage){1,sizeof(f->storage),&f->a,host(f->capacities,sizeof(f->capacities)),alloc(sizeof(f->capacities))};
    lie_error e={0};lie_status status=lie_cuda_attn_multi_storage_validate(&f->storage,&e);
    if(status!=LIE_OK)fprintf(stderr,"Storage fixture: %s\n",e.message);
    assert(status==LIE_OK);
}
static const fixture *active;
static unsigned calls,expected[12],expected_n,fail_at;
static unsigned stream_index;
static lie_status step(unsigned kind) {
    assert(calls<expected_n && expected[calls]==kind);++calls;return calls==fail_at?LIE_BACKEND_FAILED:LIE_OK;
}
lie_status lie_cuda_attn_prep_multi_storage_enqueue(const lie_cuda_attn_multi_storage *s,lie_cuda_span guard,lie_error *e) {
    (void)e;assert(active && s==&active->storage && (guard.bytes==0 || guard.bytes>=4));return step(1);
}
lie_status lie_cuda_qsa_pool_multi_storage_enqueue(const lie_cuda_attn_multi_storage *s,lie_error *e) {
    (void)e;assert(active && s==&active->storage && s->args->index.pool_status.bytes==12);return step(2);
}
lie_status lie_cuda_qsa_rows_storage_guarded_enqueue(const lie_cuda_qsa_score_args *q,uint32_t capacity,lie_cuda_span guard,lie_error *e) {
    assert(active && lie_cuda_qsa_score_storage_guard_validate(q,capacity,guard,e)==LIE_OK);
    stream_index=3;for(unsigned s=0;s<3;++s)if(q->position.data==active->positions[s].data)stream_index=s;
    assert(stream_index<3);unsigned s=stream_index,at=s==0?0:s==1?1:4;
    assert(capacity==active->capacities[s] && q->capacity==active->a.prep.capacity);
    assert(q->context==active->segments[s].first+active->segments[s].rows);
    assert(q->scores.data==(char*)active->a.index.scores.data+(uint64_t)at*((q->capacity+3)/4)*4);
    assert(q->keys.bytes==(uint64_t)capacity*256 && q->pool_status.data==(char*)active->a.index.pool_status.data+s*4);
    return step(3);
}
lie_status lie_cuda_qsa_select_guarded_enqueue(const lie_cuda_qsa_select_args *k,lie_cuda_span pool,lie_cuda_span rows,lie_error *e) {
    assert(active && stream_index<3 && lie_cuda_qsa_select_guard_validate(k,pool,rows,e)==LIE_OK);
    assert(k->position.data==active->positions[stream_index].data && k->capacity==active->a.prep.capacity);
    assert(k->context<=active->capacities[stream_index]);return step(4);
}
lie_status lie_cuda_attention_multi_storage_enqueue(const lie_cuda_attn_multi_storage *s,lie_error *e) {
    (void)e;assert(active && s==&active->storage);return step(5);
}
static void run(fixture *f) {
    active=f;expected_n=0;expected[expected_n++]=1;expected[expected_n++]=2;
    for(unsigned s=0;s<3;++s)if((f->segments[s].first+f->segments[s].rows)/4>512) { expected[expected_n++]=3;expected[expected_n++]=4; }
    expected[expected_n++]=5;calls=fail_at=0;fixture before;memcpy(&before,f,sizeof(before));
    assert(lie_cuda_attn_multi_storage_enqueue(&f->storage,NULL)==LIE_OK && calls==expected_n && !memcmp(f,&before,sizeof(before)));
    lie_cuda_span guard=alloc(4);calls=0;
    assert(lie_cuda_attn_multi_storage_guard_enqueue(&f->storage,guard,NULL)==LIE_OK && calls==expected_n);
    for(unsigned at=1;at<=expected_n;++at) {
        calls=0;fail_at=at;
        assert(lie_cuda_attn_multi_storage_guard_enqueue(&f->storage,guard,NULL)==LIE_BACKEND_FAILED && calls==at && !memcmp(f,&before,sizeof(before)));
    }
    fail_at=0;active=NULL;
    uint64_t nch=((f->a.prep.capacity<2051?f->a.prep.capacity:2051)+511)/512;
    for(unsigned s=0;s<3;++s) {
        lie_cuda_attn_prep_args p;lie_cuda_qsa_score_args q;lie_cuda_qsa_select_args k;lie_cuda_attention_args t;
        lie_cuda_attn_multi_storage_views(&f->storage,s,&p,&q,&k,&t);
        unsigned offset=s==0?0:s==1?1:4;
        assert(p.capacity==f->capacities[s] && t.capacity==p.capacity && q.capacity==f->a.prep.capacity && k.capacity==q.capacity);
        assert(t.partial_o.data==(char*)f->a.attention.partial_o.data+(uint64_t)offset*nch*6144*4);
        assert(t.partial_o.bytes==(uint64_t)p.rows*nch*6144*4);
        assert(lie_cuda_attn_prep_validate(&p,(lie_cuda_attn_prep_sizes[1]){{0}},NULL)==LIE_OK);
        if(q.capacity>2048)assert(lie_cuda_qsa_score_storage_validate(&q,p.capacity,(lie_cuda_qsa_score_sizes[1]){{0}},NULL)==LIE_OK);
        else assert(!q.scores.data && !q.scores.bytes && !k.scores.data && !k.scores.bytes);
    }
}
static void refused(fixture *f) {
    fixture before;memcpy(&before,f,sizeof(before));calls=0;lie_error error={0};
    assert(lie_cuda_attn_multi_storage_enqueue(&f->storage,&error)==LIE_INVALID && !calls && error.message[0] && !memcmp(f,&before,sizeof(before)));
}
static void emit(const fixture *f,unsigned ordinal) {
    printf("%s{\"bits\":%u,\"fixed\":%u,\"capacities\":[%u,%u,%u],\"segments\":[",ordinal?",":"",f->a.prep.bits,f->a.prep.capacity,
        f->capacities[0],f->capacities[1],f->capacities[2]);
    for(unsigned s=0;s<3;++s)printf("%s[%u,%u]",s?",":"",f->segments[s].first,f->segments[s].rows);
    printf("],\"loans\":[");
    for(unsigned s=0;s<3;++s) {
        printf("%s[",s?",":"");
        for(unsigned k=0;k<12;++k)printf("%s[%" PRIu64 ",%" PRIu64 "]",k?",":"",f->loans[s][k].address,f->loans[s][k].bytes);
        printf("]");
    }
    printf("],\"views\":[");
    for(unsigned s=0;s<3;++s) {
        lie_cuda_attn_prep_args p;lie_cuda_qsa_score_args q;lie_cuda_qsa_select_args k;lie_cuda_attention_args t;
        lie_cuda_attn_multi_storage_views(&f->storage,s,&p,&q,&k,&t);
        uint64_t score_offset=q.scores.data?(uintptr_t)q.scores.data-(uintptr_t)f->a.index.scores.data:0;
        printf("%s{\"capacity\":%u,\"end\":%u,\"score_stride\":%u,\"score_offset\":%" PRIu64 ",\"score_bytes\":%" PRIu64 ",\"partial_offset\":%" PRIu64 ",\"partial_bytes\":%" PRIu64 "}",
            s?",":"",p.capacity,p.context,(q.capacity+3)/4,score_offset,q.scores.bytes,
            (uint64_t)((uintptr_t)t.partial_o.data-(uintptr_t)f->a.attention.partial_o.data),t.partial_o.bytes);
    }
    int32_t ints[18];int64_t pointers[36];lie_row_tables_info z;
    assert(lie_row_tables_pack(&f->a.tables,host(ints,sizeof(ints)),host(pointers,sizeof(pointers)),(lie_row_tables_span){0},&z,NULL)==LIE_OK);
    printf("],\"ints\":[");for(unsigned i=0;i<18;++i)printf("%s%d",i?",":"",ints[i]);
    printf("],\"pointers\":[");for(unsigned i=0;i<36;++i)printf("%s%" PRId64,i?",":"",pointers[i]);
    printf("]}");
}
int main(int argc,char **argv) {
    assert(argc==1 || (argc==2 && !strcmp(argv[1],"--oracle")));int oracle=argc==2;
    fixture f;unsigned geometries=0;
    const unsigned fixed[]={128,1024,8199,262151,1048583};
    if(oracle)printf("[");
    for(unsigned bits=0;bits<=8;bits+=8)for(unsigned c=0;c<5;++c)for(unsigned rotation=0;rotation<3;++rotation) {
        init(&f,bits,fixed[c],rotation);run(&f);if(oracle)emit(&f,geometries);++geometries;
    }
    if(oracle) { puts("]");return 0; }
#define REJECT(change) do {init(&f,8,262151,0);change;refused(&f);}while(0)
    REJECT(f.storage.abi_version=0);REJECT(f.storage.struct_bytes--);REJECT(f.storage.args=NULL);
    REJECT(f.storage.capacities.bytes--);REJECT(f.storage.capacities.data=NULL);REJECT(f.storage.device_capacities.bytes--);
    REJECT(f.storage.device_capacities.data=f.capacities);REJECT(f.capacities[0]=0);
    REJECT(f.capacities[2]=f.segments[2].first+f.segments[2].rows-1);REJECT(f.capacities[0]++);
    REJECT(f.storage.device_capacities=f.a.prep.position);REJECT(f.storage.device_capacities.data=(char*)f.a.prep.k.data+f.a.prep.k.bytes-4);
    REJECT(f.loans[2][11].bytes--);REJECT(f.loans[2][0].bytes--);REJECT(f.loans[1][0].address=f.loans[0][6].address);
    REJECT(f.loans[2][11].address=(uintptr_t)f.storage.device_capacities.data);
    REJECT(f.a.index.queries.bytes--);REJECT(f.a.index.keys.bytes--);REJECT(f.a.selection.scores.bytes--);REJECT(f.a.attention.q.bytes--);
    REJECT(f.a.attention.k.bytes++);REJECT(f.a.prep.k.bytes++);REJECT(f.a.prep.rope=alloc(4));REJECT(f.a.index.delta=alloc(4));
    init(&f,8,262151,0);calls=0;
    assert(lie_cuda_attn_multi_storage_guard_enqueue(&f.storage,f.storage.device_capacities,NULL)==LIE_INVALID && !calls);
    assert(lie_cuda_attn_multi_storage_guard_enqueue(&f.storage,(lie_cuda_span){0},NULL)==LIE_INVALID && !calls);
    puts("Dynamic multi storage: dense/sparse mixed capacities, fixed strides, aliases and fail-stop order PASS (HOST ONLY)");
    printf("Dynamic multi storage geometries: %u\n",geometries);return 0;
}
