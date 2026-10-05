/* SPDX-License-Identifier: MIT */
/* CPU shape/alias checks only; no numerical forward. */
#include "lie/cuda_qsa_score.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
int main(void) {
    lie_error e={0};lie_cuda_qsa_score_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=33,.capacity=1048576,.context=262144,.budget=2048,.section_h=11,.section_w=10,.epsilon=1e-6f,.stream=(void*)1};lie_cuda_qsa_score_sizes s;
    assert(lie_cuda_qsa_score_layout(&a,&s,&e)==LIE_OK && s.blocks==262144 && s.launch_blocks==65536 && s.keys==268435456 && s.scores==34603008);
    lie_cuda_span *p[]={&a.position,&a.keys,&a.pooled,&a.queries,&a.scale,&a.inv_freq,&a.rope,&a.delta,&a.scores,&a.pool_status,&a.row_status};
    uint64_t n[]={s.position,s.keys,s.pooled,s.queries,s.scale,s.inv_freq,s.rope,s.delta,s.scores,s.pool_status,s.row_status};
    uintptr_t at=0x1000;for (unsigned i=0;i<11;++i) if (n[i]) { *p[i]=(lie_cuda_span){(void*)at,n[i]};at+=n[i]+16; }
    assert(lie_cuda_qsa_score_validate(&a,&s,&e)==LIE_OK);
    lie_cuda_span guard={(void*)at,4};
    assert(lie_cuda_qsa_score_guard_validate(&a,guard,&e)==LIE_OK);
    assert(lie_cuda_qsa_score_guard_validate(&a,a.pool_status,&e)==LIE_INVALID);
    assert(lie_cuda_qsa_score_guard_validate(&a,(lie_cuda_span){0},&e)==LIE_INVALID);
    /* A whole prompt piece has no score/query/row-status allocation. The
     * single immutable pool status is retained across its smaller windows. */
    lie_cuda_qsa_score_args pool=a;pool.rows=2048;
    pool.queries=pool.scores=pool.row_status=(lie_cuda_span){0};
    assert(lie_cuda_qsa_pool_validate(&pool,&s,&e)==LIE_OK && !s.queries && !s.scores && !s.row_status);
    assert(s.keys==268435456 && s.pooled==67108864 && s.pool_status==4);
    assert(lie_cuda_qsa_pool_guard_validate(&pool,guard,&e)==LIE_OK);
    assert(lie_cuda_qsa_score_validate(&pool,&s,&e)==LIE_INVALID);
    lie_cuda_span *unused[]={&pool.queries,&pool.scores,&pool.row_status};
    for(unsigned i=0;i<3;++i) {
        *unused[i]=(lie_cuda_span){guard.data,4};assert(lie_cuda_qsa_pool_validate(&pool,&s,&e)==LIE_INVALID);
        *unused[i]=(lie_cuda_span){NULL,4};assert(lie_cuda_qsa_pool_validate(&pool,&s,&e)==LIE_INVALID);
        *unused[i]=(lie_cuda_span){0};
    }
    lie_cuda_span *used[]={&pool.position,&pool.keys,&pool.pooled,&pool.scale,&pool.inv_freq,&pool.pool_status};
    for(unsigned i=0;i<6;++i) {
        lie_cuda_span saved=*used[i];--used[i]->bytes;assert(lie_cuda_qsa_pool_validate(&pool,&s,&e)==LIE_INVALID);*used[i]=saved;
        assert(lie_cuda_qsa_pool_guard_validate(&pool,saved,&e)==LIE_INVALID);
        if(i) { used[i]->data=pool.position.data;assert(lie_cuda_qsa_pool_validate(&pool,&s,&e)==LIE_INVALID);*used[i]=saved; }
    }
    assert(lie_cuda_qsa_pool_guard_validate(&pool,(lie_cuda_span){0},&e)==LIE_INVALID);
    assert(lie_cuda_qsa_pool_layout(NULL,&s,&e)==LIE_INVALID);
    pool.rows=65536;assert(lie_cuda_qsa_pool_layout(&pool,&s,&e)==LIE_INVALID);
    lie_cuda_qsa_score_args b=a;b.queries.bytes--;assert(lie_cuda_qsa_score_validate(&b,&s,&e)==LIE_INVALID);
    b=a;b.row_status.data=b.pool_status.data;assert(lie_cuda_qsa_score_validate(&b,&s,&e)==LIE_INVALID);
    b=a;b.keys.data=(void*)(UINTPTR_MAX-3);assert(lie_cuda_qsa_score_validate(&b,&s,&e)==LIE_INVALID);
    b=a;b.keys.data=(void*)0x1002;assert(lie_cuda_qsa_score_validate(&b,&s,&e)==LIE_INVALID);
    b=a;b.context=32;assert(lie_cuda_qsa_score_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.context=b.capacity+1;assert(lie_cuda_qsa_score_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.epsilon=NAN;assert(lie_cuda_qsa_score_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.epsilon=0;assert(lie_cuda_qsa_score_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.section_h=12;assert(lie_cuda_qsa_score_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.budget=2047;assert(lie_cuda_qsa_score_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.delta=(lie_cuda_span){(void*)at,4};assert(lie_cuda_qsa_score_validate(&b,&s,&e)==LIE_INVALID);
    b.rope_mode=LIE_QSA_ROPE_OFFSET;assert(lie_cuda_qsa_score_validate(&b,&s,&e)==LIE_OK);
    b.rope_mode=LIE_QSA_ROPE_AXES;b.delta=(lie_cuda_span){0};b.rope=(lie_cuda_span){(void*)at,(uint64_t)a.capacity*12};assert(lie_cuda_qsa_score_validate(&b,&s,&e)==LIE_OK);
    b.rope.bytes--;assert(lie_cuda_qsa_score_validate(&b,&s,&e)==LIE_INVALID);
    assert(lie_cuda_qsa_score_layout(NULL,&s,&e)==LIE_INVALID);
    puts("QSA scoring shape, rotary history, extent and alias contracts: PASS (CPU ONLY)");return 0;
}
