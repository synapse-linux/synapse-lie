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
