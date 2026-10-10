/* SPDX-License-Identifier: MIT */
/* Synthetic byte packing and address arithmetic only; no device access. */
#include "lie/weights.h"
#include "lie/cuda_experts.h"
#include <assert.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
static lie_cuda_span span(uintptr_t p) { return (lie_cuda_span){(void *)p,1024*1024}; }
int main(void) {
    lie_error e={0};unsigned cases=0;
    for (uint32_t n=32;n<=96;n+=32) for (uint32_t k=32;k<=160;k+=32) for (unsigned matrices=1;matrices<=2;++matrices) {
        size_t bytes;lie_affine4_layout raw;
        assert(lie_expert4_bytes(n,k,matrices,&bytes,&e)==LIE_OK && lie_affine4_plan(n,k,0,&raw,&e)==LIE_OK);
        unsigned char *input=malloc(raw.bytes),*packed=malloc(bytes+2);assert(input&&packed);
        memset(packed,0xa5,bytes+2);
        for (unsigned m=0;m<matrices;++m) {
            for (size_t i=0;i<raw.bytes;++i) input[i]=(unsigned char)(i*73+m*29+17);
            assert(lie_expert4_pack(n,k,matrices,m,input,raw.bytes,packed+1,bytes,&e)==LIE_OK);
            /* Invert by original row/column coordinates, independently of pack's loop order. */
            for (uint32_t r=0;r<n;++r) for (uint32_t c=0;c<k;++c) {
                size_t block=(((size_t)(r/32)*(k/32)+c/32)*matrices+m)*640;
                unsigned lane=(r%8)*4+(c%32)/8,j=(r%32)/8,nib=c%8;
                size_t word=block+(lane*4+j)*4;
                unsigned slot=nib/2+4*(nib%2);
                unsigned got=(packed[1+word+slot/2]>>(4*(slot%2)))&15;
                unsigned want=(input[(size_t)r*(k/2)+c/2]>>(4*(c%2)))&15;
                assert(got==want);
            }
            for (uint32_t r=0;r<n;++r) for (uint32_t g=0;g<k/32;++g) for (unsigned which=0;which<2;++which) {
                size_t block=(((size_t)(r/32)*(k/32)+g)*matrices+m)*640;
                size_t at=block+512+(((r%8)/2)*8+which*4+(r%32)/8)*4+(r%2)*2;
                size_t from=(which?raw.biases_offset:raw.scales_offset)+((size_t)r*(k/32)+g)*2;
                assert(!memcmp(packed+1+at,input+from,2));
            }
        }
        assert(packed[0]==0xa5 && packed[bytes+1]==0xa5);
        assert(lie_expert4_pack(n,k,matrices,matrices,input,raw.bytes,packed+1,bytes,&e)==LIE_INVALID);
        assert(lie_expert4_pack(n,k,matrices,0,input,raw.bytes-1,packed+1,bytes,&e)==LIE_INVALID);
        free(input);free(packed);++cases;
    }
    size_t size;assert(lie_expert4_bytes(31,32,1,&size,&e)==LIE_INVALID);
    assert(lie_expert4_bytes(32,32,3,&size,&e)==LIE_INVALID);
    lie_cuda_expert_plan p={.abi_version=1,.struct_bytes=sizeof(p),.rows=513,.slots=3,.experts=7,.stream=(void *)1,
        .picks=span(0x1000000),.members=span(0x2000000),.items=span(0x3000000),.counts=span(0x4000000),.rank=span(0x5000000),.hist=span(0x6000000)};
    lie_cuda_expert_plan_sizes s;
    assert(lie_cuda_expert_plan_validate(&p,&s,&e)==LIE_OK && s.pairs==1539 && s.max_items==103 && s.tile==16 && s.hist_bytes==56);
    lie_cuda_expert_plan bad=p;bad.experts=1025;assert(lie_cuda_expert_plan_validate(&bad,&s,&e)==LIE_INVALID);
    bad=p;bad.rank.bytes=0;assert(lie_cuda_expert_plan_validate(&bad,&s,&e)==LIE_INVALID);
    bad=p;bad.counts.data=p.picks.data;assert(lie_cuda_expert_plan_validate(&bad,&s,&e)==LIE_INVALID);
    bad=p;bad.rows=UINT32_MAX;assert(lie_cuda_expert_plan_layout(&bad,&s,&e)==LIE_INVALID);
    lie_cuda_expert_args a={.plan=p,.launch={1,sizeof(lie_cuda_expert_launch),32,16,0},.k=32,.n=32,.input_stride=40,.epilogue=2,
        .x=span(0x7000000),.weights=span(0x8000000),.output=span(0x9000000)};
    lie_cuda_expert_sizes sizes;assert(lie_cuda_expert_validate(&a,&sizes,&e)==LIE_OK && sizes.weight_bytes==8960 && sizes.output_bytes==1539*32*2);
    a.launch.decode_blocks_gate=536870911u;
    assert(lie_cuda_expert_validate(&a,&sizes,&e)==LIE_INVALID);a.launch.decode_blocks_gate=16;
    a.limit=NAN;assert(lie_cuda_expert_validate(&a,&sizes,&e)==LIE_INVALID);a.limit=0;
    a.output.data=a.x.data;assert(lie_cuda_expert_validate(&a,&sizes,&e)==LIE_INVALID);a.output=span(0x9000000);
    a.epilogue=3;assert(lie_cuda_expert_validate(&a,&sizes,&e)==LIE_INVALID);
    a.plan.prefill=1;assert(lie_cuda_expert_validate(&a,&sizes,&e)==LIE_OK);
    printf("Expert4: %u packing shapes and bounded launch contracts PASS (CPU ONLY)\n",cases);
    return 0;
}
