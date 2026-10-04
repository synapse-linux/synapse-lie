/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* Original tiled layout from TensorFold v0.6.1 qwen4_exp/cuda/qmm.py,
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788 (Apache-2.0).
 * Retain third_party/tensorfold-v061-path/LICENSE and NOTICE.
 * Checked C17 staging/ownership: Synapse contributors (MIT). */
#include "lie/weights.h"
#include <stdio.h>
#include <string.h>
static lie_status fail(lie_error *e,lie_status code,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return code;
}
lie_status lie_affine4_tiled_plan(uint32_t n,uint32_t k,lie_affine4_layout *out,lie_error *e) {
    if(!out || !n || n>UINT32_MAX-127 || !k || k%32)
        return fail(e,LIE_INVALID,"Invalid tiled affine4/group32 dimensions");
    uint32_t padded=((n+63)/64)*64;
    uint64_t words=(uint64_t)padded*(k/2),params=(uint64_t)n*(k/16);
    if(words+2*params>SIZE_MAX)return fail(e,LIE_RESOURCE_LIMIT,"Tiled affine4 layout exceeds addressable bytes");
    *out=(lie_affine4_layout){n,k,padded,(size_t)words,(size_t)words,(size_t)(words+params),(size_t)(words+2*params)};
    return LIE_OK;
}
lie_status lie_affine4_pack_tiled(uint32_t n,uint32_t k,const void *src,size_t src_bytes,void *dst,size_t dst_bytes,lie_error *e) {
    lie_affine4_layout raw,tiled;lie_status status=lie_affine4_plan(n,k,0,&raw,e);if(status!=LIE_OK)return status;
    status=lie_affine4_tiled_plan(n,k,&tiled,e);if(status!=LIE_OK)return status;
    if(!src || !dst)return fail(e,LIE_INVALID,"Missing tiled affine4 packing buffer");
    if(src_bytes<raw.bytes || dst_bytes<tiled.bytes)return fail(e,LIE_BUFFER_SMALL,"Tiled affine4 packing buffer is too small");
    uintptr_t a=(uintptr_t)src,b=(uintptr_t)dst;
    if(raw.bytes>UINTPTR_MAX-a || tiled.bytes>UINTPTR_MAX-b || (a<b+tiled.bytes && b<a+raw.bytes))
        return fail(e,LIE_INVALID,"Tiled affine4 packing buffers overlap or overflow");
    const unsigned char *input=src;unsigned char *output=dst;size_t groups=k/32;
    memset(output,0,tiled.bytes);
    for(uint32_t row=0;row<n;++row)for(size_t group=0;group<groups;++group) {
        size_t word=(((size_t)(row/64)*groups+group)*64+row%64)*16;
        memcpy(output+word,input+(size_t)row*(k/2)+group*16,16);
        size_t from=((size_t)row*groups+group)*2,to=(group*n+row)*2;
        memcpy(output+tiled.scales_offset+to,input+raw.scales_offset+from,2);
        memcpy(output+tiled.biases_offset+to,input+raw.biases_offset+from,2);
    }
    return LIE_OK;
}
