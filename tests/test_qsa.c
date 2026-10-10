/* SPDX-License-Identifier: MIT */
/* CPU contracts only, no score calculation or model forward. */
#include "lie/cuda_qsa.h"
#include "lie/cuda_cache_extent.h"
#include <assert.h>
#include <stdio.h>
int main(void) {
    lie_error e={0};lie_cuda_qsa_select_args a={.abi_version=1,.struct_bytes=sizeof(a),.rows=33,.capacity=1048576,.context=131072,.budget=2048,.ratio=4,.stream=(void*)1};lie_cuda_qsa_select_sizes s;
    assert(lie_cuda_qsa_select_layout(&a,&s,&e)==LIE_OK && s.blocks==262144 && s.launch_blocks==32768 && !s.tiled && s.top==512 && s.id_width==2052);
    a.position=(lie_cuda_span){(void*)0x1000,4};a.scores=(lie_cuda_span){(void*)0x100000,s.scores};a.ids=(lie_cuda_span){(void*)0x4000000,s.ids};
    a.counts=(lie_cuda_span){(void*)0x5000000,s.counts};a.sparse=(lie_cuda_span){(void*)0x6000000,s.sparse};a.status=(lie_cuda_span){(void*)0x7000000,s.status};
    assert(lie_cuda_qsa_select_validate(&a,&s,&e)==LIE_OK);a.context++;assert(lie_cuda_qsa_select_validate(&a,&s,&e)==LIE_OK && s.tiled);
    lie_cuda_span global={(void*)0x8000000,4},upstream={(void*)0x9000000,s.status};
    assert(lie_cuda_qsa_select_guard_validate(&a,global,upstream,&e)==LIE_OK);
    assert(lie_cuda_qsa_select_guard_validate(&a,a.status,upstream,&e)==LIE_INVALID);
    assert(lie_cuda_qsa_select_guard_validate(&a,global,global,&e)==LIE_INVALID);
    assert(lie_cuda_qsa_select_guard_validate(&a,(lie_cuda_span){0},upstream,&e)==LIE_INVALID);
    lie_cuda_qsa_select_args b=a;b.ids.bytes--;assert(lie_cuda_qsa_select_validate(&b,&s,&e)==LIE_INVALID);
    b=a;b.status.data=b.counts.data;assert(lie_cuda_qsa_select_validate(&b,&s,&e)==LIE_INVALID);
    b=a;b.scores.data=(void*)(UINTPTR_MAX-3);assert(lie_cuda_qsa_select_validate(&b,&s,&e)==LIE_INVALID);
    b=a;b.position.data=(void*)0x1002;assert(lie_cuda_qsa_select_validate(&b,&s,&e)==LIE_INVALID);
    b=a;b.stream=NULL;assert(lie_cuda_qsa_select_validate(&b,&s,&e)==LIE_INVALID);
    b=a;b.context=32;assert(lie_cuda_qsa_select_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.context=b.capacity+1;assert(lie_cuda_qsa_select_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.capacity=LIE_CUDA_CACHE_PHYSICAL_MAX+1;assert(lie_cuda_qsa_select_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.ratio=0;assert(lie_cuda_qsa_select_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.budget=2047;assert(lie_cuda_qsa_select_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.rows=65536;assert(lie_cuda_qsa_select_layout(&b,&s,&e)==LIE_INVALID);
    b=a;b.ratio=3;b.budget=2049;assert(lie_cuda_qsa_select_layout(&b,&s,&e)==LIE_OK && s.top==683);
    assert(lie_cuda_qsa_select_layout(NULL,&s,&e)==LIE_INVALID);puts("QSA selection shape, threshold, extent and alias contracts: PASS (CPU ONLY)");return 0;
}
