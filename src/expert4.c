/* SPDX-License-Identifier: MIT */
/* Packing derived from TensorFold experts.py at 191188075bca56a7c71074a79375eb4c1cb22e1c.
 * Copyright (c) 2026 TensorFold contributors. See third_party/TensorFold-LICENSE.
 * C17 checked byte staging: Copyright (c) 2026 Synapse contributors. */
#include "lie/weights.h"
#include <stdio.h>
static lie_status fail(lie_error *e,const char *message) {
    if (e) snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
lie_status lie_expert4_bytes(uint32_t n,uint32_t k,uint32_t matrices,size_t *bytes,lie_error *e) {
    if (!bytes || !n || !k || n%32 || k%32 || !matrices || matrices>2)
        return fail(e,"Expected aligned group32 expert dimensions and one or two matrices");
    uint64_t blocks=(uint64_t)(n/32)*(k/32);
    if (blocks>SIZE_MAX/(640u*matrices)) return fail(e,"Expert packed byte size overflow");
    *bytes=(size_t)blocks*640*matrices;return LIE_OK;
}
lie_status lie_expert4_pack(uint32_t n,uint32_t k,uint32_t matrices,uint32_t slot,
                           const void *src,size_t src_bytes,void *dst,size_t dst_bytes,lie_error *e) {
    size_t size;lie_affine4_layout raw;
    lie_status s=lie_expert4_bytes(n,k,matrices,&size,e);if (s!=LIE_OK) return s;
    s=lie_affine4_plan(n,k,0,&raw,e);if (s!=LIE_OK) return s;
    uintptr_t x=(uintptr_t)src,y=(uintptr_t)dst;
    if (!src || !dst || slot>=matrices || raw.bytes>src_bytes || size>dst_bytes ||
        raw.bytes>UINTPTR_MAX-x || size>UINTPTR_MAX-y || (x<y+size && y<x+raw.bytes))
        return fail(e,"Invalid expert packing buffers, overlap or slot");
    const unsigned char *input=src;unsigned char *output=dst;uint32_t groups=k/32;
    for (uint32_t block=0;block<n/32;++block) for (uint32_t group=0;group<groups;++group) {
        unsigned char *to=output+(((size_t)block*groups+group)*matrices+slot)*640;
        for (unsigned lane=0;lane<32;++lane) for (unsigned j=0;j<4;++j) {
            size_t row=block*32+j*8+lane/4;
            size_t at=row*(k/2)+group*16+(lane%4)*4;
            uint32_t word=0;
            for (unsigned nib=0;nib<8;++nib) {
                unsigned q=(input[at+nib/2]>>(4*(nib%2)))&15;
                word|=(uint32_t)q<<(4*(nib/2+4*(nib%2)));
            }
            size_t offset=(lane*4+j)*4;
            for (unsigned b=0;b<4;++b) to[offset+b]=(unsigned char)(word>>(8*b));
        }
        for (unsigned quad=0;quad<4;++quad) for (unsigned which=0;which<2;++which)
            for (unsigned j=0;j<4;++j) for (unsigned h=0;h<2;++h) {
                size_t row=block*32+j*8+quad*2+h;
                size_t at=(which?raw.biases_offset:raw.scales_offset)+(row*groups+group)*2;
                size_t offset=512+((quad*8+which*4+j)*2+h)*2;
                to[offset]=input[at];to[offset+1]=input[at+1];
            }
    }
    return LIE_OK;
}
