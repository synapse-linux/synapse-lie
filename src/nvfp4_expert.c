/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* Byte layout derived from pinned TensorFold v0.6.1
 * tensorfold/cuda/nvfp4/experts.py::_pack (17c73e189f5e6a5304cda7ea37f086f9c49b4788).
 * Upstream LICENSE/NOTICE: third_party/tensorfold-v061-path. */
#include "lie/nvfp4_expert.h"
#include <stdio.h>

static lie_status fail(lie_error *e,lie_status s,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return s;
}
static int disjoint(const void *a,size_t an,const void *b,size_t bn) {
    uintptr_t x=(uintptr_t)a,y=(uintptr_t)b;
    return x<=UINTPTR_MAX-an && y<=UINTPTR_MAX-bn && (x+an<=y || y+bn<=x);
}
lie_status lie_nvfp4_expert_bytes(uint32_t n,uint32_t k,uint32_t matrices,
                                 size_t *bytes,lie_error *e) {
    if(!bytes || !n || !k || n%32 || k%32 || !matrices || matrices>2)
        return fail(e,LIE_INVALID,"Expected aligned NVFP4 expert dimensions and one or two matrices");
    uint64_t blocks=(uint64_t)(n/32)*(k/32);
    if(blocks>SIZE_MAX/(LIE_NVFP4_EXPERT_BLOCK_BYTES*matrices))
        return fail(e,LIE_RESOURCE_LIMIT,"NVFP4 expert packed size overflows");
    *bytes=(size_t)blocks*LIE_NVFP4_EXPERT_BLOCK_BYTES*matrices;
    return LIE_OK;
}
lie_status lie_nvfp4_expert_pack(uint32_t n,uint32_t k,uint32_t matrices,uint32_t slot,
                                const void *codes,size_t codes_bytes,
                                const void *scales,size_t scales_bytes,
                                void *out,size_t out_bytes,lie_error *e) {
    size_t total;
    lie_status st=lie_nvfp4_expert_bytes(n,k,matrices,&total,e);if(st!=LIE_OK)return st;
    uint64_t elements=(uint64_t)n*k;
    if(!codes || !scales || !out || slot>=matrices || elements/2>SIZE_MAX ||
       elements/16>SIZE_MAX || codes_bytes<elements/2 || scales_bytes<elements/16 || out_bytes<total ||
       !disjoint(codes,(size_t)(elements/2),out,total) ||
       !disjoint(scales,(size_t)(elements/16),out,total))
        return fail(e,LIE_INVALID,"Invalid NVFP4 expert source, output or matrix slot");
    const unsigned char *w=codes,*s=scales;
    unsigned char *dst=out;
    uint32_t ng=k/32;
    for(uint32_t cb=0;cb<n/32;++cb)for(uint32_t g=0;g<ng;++g) {
        unsigned char *block=dst+(((size_t)cb*ng+g)*matrices+slot)*LIE_NVFP4_EXPERT_BLOCK_BYTES;
        /* Python reshape [j=4,gq=8,g,h=2,t=4,q=4], then
         * permute [g,gq,t,j]. The nibble slot is 2h + q//2 + 4(q%2). */
        for(uint32_t gq=0;gq<8;++gq)for(uint32_t t=0;t<4;++t)for(uint32_t j=0;j<4;++j) {
            uint32_t row=cb*32+j*8+gq,word=0;
            for(uint32_t h=0;h<2;++h)for(uint32_t q=0;q<4;++q) {
                uint32_t col=g*32+h*16+t*4+q;
                uint8_t byte=w[(size_t)row*(k/2)+col/2];
                uint32_t code=(byte>>(4*(col&1u)))&15u;
                uint32_t nib=2*h+q/2+4*(q&1u);
                word|=code<<(4*nib);
            }
            size_t at=((gq*4+t)*4+j)*4;
            for(uint32_t b=0;b<4;++b)block[at+b]=(unsigned char)(word>>(8*b));
        }
        /* Python scale permute [g,t,h,j,c], 64 bytes in one block. */
        for(uint32_t t=0;t<4;++t)for(uint32_t h=0;h<2;++h)
            for(uint32_t j=0;j<4;++j)for(uint32_t c=0;c<2;++c) {
                uint32_t row=cb*32+j*8+t*2+c;
                size_t src=(size_t)row*(k/16)+g*2+h;
                size_t at=512+(((t*2+h)*4+j)*2+c);
                block[at]=s[src];
            }
    }
    return LIE_OK;
}
