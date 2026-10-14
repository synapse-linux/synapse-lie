/* SPDX-License-Identifier: MIT */
/* Address arithmetic only; fake addresses are never dereferenced. */
#include "lie/cuda_qmm.h"
#include <assert.h>
#include <stdio.h>
static lie_cuda_span span(uintptr_t p) { return (lie_cuda_span){(void *)p,16u*1024u*1024u}; }
int main(void) {
    lie_cuda_qmm_args a={.abi_version=LIE_CUDA_QMM_ABI,.struct_bytes=sizeof(a),
        .m=7,.n=65,.k=512,.input_stride=520,.output_f32=1,.stream=(void *)1,
        .x=span(0x10000000),.words=span(0x20000000),.scales=span(0x30000000),
        .biases=span(0x40000000),.sums=span(0x50000000),.output=span(0x60000000)};
    lie_error e; lie_cuda_qmm_sizes s;
    /* Golden dispatch from the recorded original graph. Row count must not
     * change decode reduction order; prefill retains its separate arithmetic.
     * HC's32-slice projections use the explicit-partial API tested below. */
    const uint32_t shapes[][3]={{10240,2560,1},{2560,2560,4},{2560,6144,8},
        {16480,2560,1},{13952,2560,1},{248320,2560,1},{10240,320,1}};
    const uint32_t rows[]={1,16,32,64,129};
    for (unsigned i=0;i<sizeof(shapes)/sizeof(shapes[0]);++i) {
        for (unsigned j=0;j<sizeof(rows)/sizeof(rows[0]);++j) {
            lie_cuda_qmm_args q=a;q.m=rows[j];q.n=shapes[i][0];q.k=q.input_stride=shapes[i][1];
            assert(lie_cuda_qmm_plan(&q,&s,&e)==LIE_OK && s.split_k==shapes[i][2]);
            assert(s.row_tile==(q.m<=16?16:q.m<=32?32:64));
            q.mode=LIE_CUDA_QMM_PREFILL;
            assert(lie_cuda_qmm_plan(&q,&s,&e)==LIE_OK && s.split_k==1 && !s.sums_bytes);
        }
    }
    assert(lie_cuda_qmm_validate(&a,&s,&e)==LIE_OK && s.split_k==2 && s.padded_n==128 && s.row_tile==16);
    assert(s.input_bytes==(6*520+512)*2 && s.output_bytes==7*65*4 && s.sums_bytes==7*16*4);
    lie_cuda_qmm_args b=a; b.output.bytes=s.output_bytes-1; assert(lie_cuda_qmm_validate(&b,&s,&e)==LIE_INVALID);
    b=a;b.output.data=b.x.data;assert(lie_cuda_qmm_validate(&b,&s,&e)==LIE_INVALID);
    b=a;b.sums.data=b.words.data;assert(lie_cuda_qmm_validate(&b,&s,&e)==LIE_INVALID);
    b=a;b.x.data=(void *)((uintptr_t)b.x.data+2);assert(lie_cuda_qmm_validate(&b,&s,&e)==LIE_INVALID);
    b=a;b.x.data=(void *)(UINTPTR_MAX-15);assert(lie_cuda_qmm_validate(&b,&s,&e)==LIE_INVALID);
    b=a;b.input_stride=513;assert(lie_cuda_qmm_plan(&b,&s,&e)==LIE_INVALID);
    b=a;b.k=511;assert(lie_cuda_qmm_plan(&b,&s,&e)==LIE_INVALID);
    b=a;b.n=UINT32_MAX;assert(lie_cuda_qmm_plan(&b,&s,&e)==LIE_INVALID);
    b=a;b.m=65536;assert(lie_cuda_qmm_plan(&b,&s,&e)==LIE_INVALID);
    b=a;b.struct_bytes--;assert(lie_cuda_qmm_plan(&b,&s,&e)==LIE_INVALID);
    b=a;b.stream=NULL;assert(lie_cuda_qmm_validate(&b,&s,&e)==LIE_INVALID);
    b=a;b.mode=LIE_CUDA_QMM_PREFILL;b.tile=4;b.sums=(lie_cuda_span){0};
    assert(lie_cuda_qmm_validate(&b,&s,&e)==LIE_OK && !s.sums_bytes && s.split_k==1);
    b.tile=LIE_CUDA_QMM_PREFILL_TILE_COUNT;assert(lie_cuda_qmm_plan(&b,&s,&e)==LIE_INVALID);
    b=a;b.k=b.input_stride=10240;b.n=324;
    assert(lie_cuda_qmm_partials_validate(&b,32,&s,&e)==LIE_OK && s.split_k==32 && s.output_bytes==32*7*324*4);
    b.output.bytes=s.output_bytes-1;assert(lie_cuda_qmm_partials_validate(&b,32,&s,&e)==LIE_INVALID);
    b.output.bytes=32*7*324*4;b.output.data=(char*)b.words.data-b.output.bytes+16;
    assert(lie_cuda_qmm_partials_validate(&b,32,&s,&e)==LIE_INVALID); /* Last slice overlaps. */
    b=a;assert(lie_cuda_qmm_partials_validate(&b,32,&s,&e)==LIE_INVALID); /* K indivisible. */
    assert(lie_cuda_qmm_partials_validate(&b,0,&s,&e)==LIE_INVALID);
    assert(lie_cuda_qmm_partials_validate(&b,3,&s,&e)==LIE_INVALID);
    assert(lie_cuda_qmm_partials_validate(&b,64,&s,&e)==LIE_INVALID);
    assert(lie_cuda_qmm_partials_validate(&b,1,&s,&e)==LIE_OK && s.split_k==1);
    b.output_f32=0;assert(lie_cuda_qmm_partials_validate(&b,2,&s,&e)==LIE_INVALID);
    b=a;b.mode=LIE_CUDA_QMM_PREFILL;assert(lie_cuda_qmm_partials_validate(&b,2,&s,&e)==LIE_INVALID);
    lie_cuda_span guard={.data=(void*)0x70000000,.bytes=4};
    assert(lie_cuda_qmm_guard_validate(&a,guard,&e)==LIE_OK);
    lie_cuda_span invalid=guard;invalid.bytes=3;assert(lie_cuda_qmm_guard_validate(&a,invalid,&e)==LIE_INVALID);
    invalid=guard;invalid.data=(void*)0x70000001;assert(lie_cuda_qmm_guard_validate(&a,invalid,&e)==LIE_INVALID);
    lie_cuda_span used[]={a.x,a.words,a.scales,a.biases,a.sums,a.output};
    for(unsigned i=0;i<6;++i) { invalid=used[i];invalid.bytes=4;assert(lie_cuda_qmm_guard_validate(&a,invalid,&e)==LIE_INVALID); }
    b=a;b.mode=LIE_CUDA_QMM_PREFILL;b.sums=(lie_cuda_span){0};assert(lie_cuda_qmm_guard_validate(&b,guard,&e)==LIE_OK);
    b=a;b.k=b.input_stride=10240;b.n=324;
    assert(lie_cuda_qmm_partials_guard_validate(&b,32,guard,&e)==LIE_OK);
    assert(lie_cuda_qmm_plan(&b,&s,&e)==LIE_OK && s.split_k==32 && s.partials_bytes==32*7*324*4);
    assert(lie_cuda_qmm_validate(&b,&s,&e)==LIE_INVALID); /* Ordinary reduction needs its own loan. */
    b.partials=span(0x70000000);
    assert(lie_cuda_qmm_validate(&b,&s,&e)==LIE_OK);
    invalid=(lie_cuda_span){b.partials.data,4};
    assert(lie_cuda_qmm_guard_validate(&b,invalid,&e)==LIE_INVALID);
    b.partials.bytes=s.partials_bytes-1;
    assert(lie_cuda_qmm_validate(&b,&s,&e)==LIE_INVALID);
    b.partials=span(0x70000000);
    invalid=(lie_cuda_span){(char*)b.output.data+31*7*324*4,4};
    assert(lie_cuda_qmm_guard_validate(&b,invalid,&e)==LIE_OK);
    assert(lie_cuda_qmm_partials_guard_validate(&b,32,invalid,&e)==LIE_INVALID);
    assert(lie_cuda_qmm_partials_guard_validate(&b,3,guard,&e)==LIE_INVALID);
    puts("CUDA affine32 C contract: PASS (CPU ONLY, NO GPU)");
    return 0;
}
