/* SPDX-License-Identifier: MIT */
/* Shared synthetic HOST fixtures; no CPU/GPU numerical forward. */
#ifndef LIE_TEST_PREFILL_STORAGE_FIXTURE_H
#define LIE_TEST_PREFILL_STORAGE_FIXTURE_H
#include "attn_block_fixture.h"
#include "../src/cuda_attn_internal.h"
#include <inttypes.h>
#include <stdio.h>
#include <string.h>

typedef struct { lie_cuda_attn_block_args a;uint32_t capacity,first;lie_cuda_span guard; } fixture;
static uintptr_t next;
static lie_cuda_span alloc(size_t n) {
    if(!n)return (lie_cuda_span){0};
    uintptr_t at=next;next+=(n+255)/256*256+256;return (lie_cuda_span){(void*)at,n};
}
static void init(fixture *f,uint32_t bits,uint32_t fixed,uint32_t actual,uint32_t first,uint32_t r) {
    memset(f,0,sizeof(*f));next=UINT64_C(0x100000000);f->capacity=actual;f->first=first;f->guard=alloc(4);
    f->a=lie_test_attn_block_make(r,fixed,1,bits,0,(void*)1,alloc);
    lie_cuda_attn_block_args *a=&f->a;a->tile_rows=r<256?r:256;a->tile_control=alloc(8);
    a->prep.context=a->index.context=a->selection.context=a->attention.context=first+r;
    a->index.rows=a->selection.rows=a->attention.rows=a->tile_rows;
    a->index.position=a->selection.position=a->attention.position=(lie_cuda_span){a->tile_control.data,4};
    a->gate.upstream_status=(lie_cuda_span){(char*)a->tile_control.data+4,4};
    a->prep.k=a->attention.k=alloc((uint64_t)actual*512*(bits?1:2));
    a->prep.v=a->attention.v=alloc((uint64_t)actual*512*(bits?1:2));
    a->prep.k_scales=a->attention.k_scales=alloc(bits?(uint64_t)actual*32:0);
    a->prep.v_scales=a->attention.v_scales=alloc(bits?(uint64_t)actual*32:0);
    a->prep.index_keys=a->index.keys=alloc((uint64_t)actual*256);
    a->index.pooled=alloc((uint64_t)((actual+3)/4)*256);
    a->index.scores=a->selection.scores=alloc(fixed>2048?(uint64_t)a->tile_rows*((fixed+3)/4)*4:0);
    a->index.pool_status=alloc(4);a->index.row_status=alloc((uint64_t)a->tile_rows*4);
    a->selection.ids=a->attention.ids=alloc((uint64_t)a->tile_rows*2052*4);
    a->selection.counts=a->attention.counts=alloc((uint64_t)a->tile_rows*4);
    a->selection.sparse=a->attention.sparse=alloc((uint64_t)a->tile_rows*4);
    a->selection.status=a->attention.selection_status=alloc((uint64_t)a->tile_rows*4);
    uint64_t nch=((fixed<2051?fixed:2051)+511)/512;
    a->attention.partial_o=alloc((uint64_t)a->tile_rows*nch*6144*4);
    a->attention.partial_m=alloc((uint64_t)a->tile_rows*nch*24*4);a->attention.partial_l=alloc((uint64_t)a->tile_rows*nch*24*4);
    a->attention.plan_status=alloc((uint64_t)a->tile_rows*4);a->attention.chunk_status=alloc((uint64_t)a->tile_rows*4);
    lie_error e={0};lie_status st=lie_cuda_attn_block_prefill_storage_validate(a,actual,f->guard,&e);
    if(st!=LIE_OK)fprintf(stderr,"Prefill fixture: %s\n",e.message);
    assert(st==LIE_OK);
}
enum { INPUT=1,PREP,POOL,DENSE,TILE,ROWS,SELECT,ATTN,GATE,OUTPUT,CHECK };
static const fixture *active;
static unsigned expected[80],count,calls,fail_at,failures,current,previous;
static lie_cuda_span upstream;
static lie_status step(unsigned kind) {
    assert(calls<count && expected[calls]==kind);++calls;if(calls==fail_at) { ++failures;return LIE_BACKEND_FAILED; }return LIE_OK;
}
static void prepare(const fixture *f,lie_cuda_span guard) {
    active=f;upstream=guard;calls=fail_at=count=current=previous=0;
    expected[count++]=INPUT;expected[count++]=PREP;expected[count++]=f->a.prep.capacity>2048?POOL:DENSE;
    for(unsigned at=0;at<f->a.prep.rows;at+=f->a.tile_rows) {
        expected[count++]=TILE;if(f->a.prep.capacity>2048) { expected[count++]=ROWS;expected[count++]=SELECT; }expected[count++]=ATTN;
    }
    expected[count++]=TILE;expected[count++]=GATE;expected[count++]=OUTPUT;expected[count++]=CHECK;assert(count<=80);
}
lie_status lie_cuda_qmm_enqueue_summed(const lie_cuda_qmm_args *a,lie_error *e) {
    assert(!upstream.data && a->output.data==active->a.input.output.data && lie_cuda_qmm_validate(a,&(lie_cuda_qmm_sizes){0},e)==LIE_OK);return step(INPUT);
}
lie_status lie_cuda_qmm_guarded_enqueue_summed(const lie_cuda_qmm_args *a,lie_cuda_span guard,lie_error *e) {
    assert(lie_cuda_qmm_guard_validate(a,guard,e)==LIE_OK);
    if(a->output.data==active->a.input.output.data) { assert(guard.data==upstream.data);return step(INPUT); }
    assert(a->output.data==active->a.output.output.data && guard.data==active->a.gate.status.data);return step(OUTPUT);
}
lie_status lie_cuda_attn_prep_enqueue(const lie_cuda_attn_prep_args *a,lie_error *e) {
    assert(!upstream.data && lie_cuda_attn_prep_validate(a,&(lie_cuda_attn_prep_sizes){0},e)==LIE_OK);
    assert(a->capacity==active->capacity && a->rows==active->a.prep.rows && a->context==active->first+a->rows);return step(PREP);
}
lie_status lie_cuda_attn_prep_guard_enqueue(const lie_cuda_attn_prep_args *a,lie_cuda_span guard,lie_error *e) {
    assert(guard.data==upstream.data && lie_cuda_attn_prep_guard_validate(a,guard,e)==LIE_OK);
    assert(a->capacity==active->capacity && a->rows==active->a.prep.rows && a->context==active->first+a->rows);return step(PREP);
}
lie_status lie_cuda_qsa_pool_storage_guarded_enqueue(const lie_cuda_qsa_score_args *a,uint32_t capacity,lie_cuda_span guard,lie_error *e) {
    assert(lie_cuda_qsa_pool_storage_guard_validate(a,capacity,guard,e)==LIE_OK);
    assert(capacity==active->capacity && a->capacity==active->a.prep.capacity && a->rows==active->a.prep.rows);
    assert(a->context==active->first+a->rows && a->position.data==active->a.prep.position.data && guard.data==active->a.prep.status.data);
    assert(!a->queries.data && !a->scores.data && !a->row_status.data);return step(POOL);
}
lie_status lie_cuda_attn_prefill_dense_reset_enqueue(const lie_cuda_attn_block_args *a,lie_error *e) {
    (void)e;assert(a->prep.projected.data==active->a.prep.projected.data && a->prep.capacity<=2048 && !a->index.scores.data && !a->selection.scores.data);return step(DENSE);
}
lie_status lie_cuda_attn_tile_control(const lie_cuda_attn_block_args *a,uint32_t offset,uint32_t prior,uint32_t finish,lie_error *e) {
    (void)e;assert(a->prep.projected.data==active->a.prep.projected.data && offset==current && prior==previous && finish==(current==a->prep.rows));return step(TILE);
}
lie_status lie_cuda_qsa_rows_storage_guarded_enqueue(const lie_cuda_qsa_score_args *a,uint32_t capacity,lie_cuda_span guard,lie_error *e) {
    assert(lie_cuda_qsa_score_storage_guard_validate(a,capacity,guard,e)==LIE_OK);
    unsigned n=active->a.prep.rows-current;if(n>active->a.tile_rows)n=active->a.tile_rows;
    assert(capacity==active->capacity && a->rows==n && a->context==active->first+current+n && a->capacity==active->a.prep.capacity);
    assert(a->queries.data==(char*)active->a.prep.iq.data+(uint64_t)current*1024 && a->queries.bytes==(uint64_t)n*1024);
    assert(a->scores.data==active->a.index.scores.data && guard.data==(char*)active->a.tile_control.data+4);return step(ROWS);
}
lie_status lie_cuda_qsa_select_guarded_enqueue(const lie_cuda_qsa_select_args *a,lie_cuda_span pool,lie_cuda_span rows,lie_error *e) {
    assert(lie_cuda_qsa_select_guard_validate(a,pool,rows,e)==LIE_OK);
    assert(a->capacity==active->a.prep.capacity && a->context==active->first+current+a->rows);return step(SELECT);
}
lie_status lie_cuda_attention_storage_enqueue(const lie_cuda_attention_args *a,uint32_t capacity,lie_error *e) {
    lie_cuda_attention_sizes z;assert(lie_cuda_attention_storage_validate(a,capacity,&z,e)==LIE_OK);
    unsigned n=active->a.prep.rows-current;if(n>active->a.tile_rows)n=active->a.tile_rows;
    assert(capacity==active->capacity && a->rows==n && a->context==active->first+current+n);
    assert(a->capacity==active->a.prep.capacity && a->q.data==(char*)active->a.prep.q.data+(uint64_t)current*12288);
    assert(a->out.data==(char*)active->a.attention.out.data+(uint64_t)current*12288);
    uint64_t nch=((a->capacity<2051?a->capacity:2051)+511)/512;
    assert(z.partial_o==(uint64_t)n*nch*6144*4 && z.k==(uint64_t)capacity*512*(a->bits?1:2));
    current+=n;previous=n;return step(ATTN);
}
lie_status lie_cuda_attn_gate_enqueue(const lie_cuda_attn_gate_args *a,lie_error *e) {
    assert(a->out.data==active->a.gate.out.data && lie_cuda_attn_gate_validate(a,&(lie_cuda_attn_gate_sizes){0},e)==LIE_OK);return step(GATE);
}
lie_status lie_cuda_attn_block_check(const lie_cuda_attn_block_args *a,lie_error *e) { (void)e;assert(a->prep.projected.data==active->a.prep.projected.data);return step(CHECK); }
static inline void run(fixture *f) {
    fixture before;memcpy(&before,f,sizeof(before));
    for(unsigned guarded=0;guarded<2;++guarded) {
        lie_cuda_span guard=guarded?f->guard:(lie_cuda_span){0};prepare(f,guard);
        assert(lie_cuda_attn_block_prefill_storage_enqueue_summed(&f->a,f->capacity,guard,NULL)==LIE_OK && calls==count && !memcmp(f,&before,sizeof(before)));
        for(unsigned i=1;i<=count;++i) {
            prepare(f,guard);fail_at=i;
            assert(lie_cuda_attn_block_prefill_storage_enqueue_summed(&f->a,f->capacity,guard,NULL)==LIE_BACKEND_FAILED && calls==i && !memcmp(f,&before,sizeof(before)));
        }
    }
    active=NULL;fail_at=0;
}
static inline void refused(fixture *f) {
    fixture before;memcpy(&before,f,sizeof(before));calls=0;lie_error e={0};
    assert(lie_cuda_attn_block_prefill_storage_validate(&f->a,f->capacity,f->guard,&e)==LIE_INVALID && e.message[0]);
    assert(lie_cuda_attn_block_prefill_storage_enqueue_summed(&f->a,f->capacity,f->guard,&e)==LIE_INVALID && !calls && !memcmp(f,&before,sizeof(before)));
}
static inline void emit(const fixture *f,unsigned ordinal) {
    lie_cuda_span spans[46];uint64_t sizes[46];lie_cuda_attn_prefill_storage_spans(&f->a,f->capacity,spans,sizes);
    printf("%s{\"bits\":%u,\"fixed\":%u,\"actual\":%u,\"first\":%u,\"rows\":%u,\"tile\":%u,\"index_bytes\":%" PRIu64 ",\"pool_bytes\":%" PRIu64 ",\"score_bytes\":%" PRIu64 ",\"partial_bytes\":%" PRIu64 ",\"windows\":[",
        ordinal?",":"",f->a.prep.bits,f->a.prep.capacity,f->capacity,f->first,f->a.prep.rows,f->a.tile_rows,sizes[14],sizes[16],sizes[18],sizes[25]);
    for(unsigned at=0;at<f->a.prep.rows;at+=f->a.tile_rows) {
        unsigned n=f->a.prep.rows-at;if(n>f->a.tile_rows)n=f->a.tile_rows;
        printf("%s[%u,%u,%u]",at?",":"",at,n,f->first+at+n);
    }
    printf("]}");
}
#endif
