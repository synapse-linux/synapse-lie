/* SPDX-License-Identifier: MIT */
/* Original TensorFold17c73e18 cuda/logprobs.py evaluation order. */
#include "cuda_logprob_keys_internal.h"
#include <limits.h>
#include <stdio.h>
#include <string.h>
static lie_status fail(lie_error *e,const char *m) {if(e)snprintf(e->message,sizeof(e->message),"%s",m);return LIE_INVALID;}
lie_status lie_cuda_logprob_keys_plan(uint32_t rows,uint32_t columns,lie_cuda_logprob_keys_sizes *out,lie_error *e) {
    if(!out || !rows || rows>65535 || !columns || (uint64_t)rows*columns*8>INT32_MAX)
        return fail(e,"Invalid original logprob-key shape or32-bit byte indexing");
    uint32_t width=(uint32_t)(UINT64_C(134217728)/(48*(uint64_t)columns));if(!width)width=1;
    if(rows>width)return fail(e,"Original logprob-key batch exceeds128MiB width");
    lie_cuda_logprob_keys_sizes z={.rows=rows,.columns=columns,.original_width=width,.operations=14,.input_bytes=(uint64_t)rows*columns*2,
        .first={0,1,2,3,4,5,6,7,8,9,10,11,12,13},.last={14,4,4,4,14,8,8,8,9,14,14,13,13,14}};
    uint64_t n=(uint64_t)rows*columns;
    for(uint32_t i=0;i<LIE_LKEY_ROLES;++i)z.bytes[i]=n*8;
    z.bytes[LIE_LKEY_VALUES]=n*4;z.bytes[LIE_LKEY_ZERO_MASK]=z.bytes[LIE_LKEY_NEGATIVE_MASK]=n;
    z.bytes[LIE_LKEY_ZERO_SCALAR]=8;z.bytes[LIE_LKEY_TOKEN_IDS]=z.bytes[LIE_LKEY_REVERSE_IDS]=(uint64_t)columns*8;
    *out=z;return LIE_OK;
}
static lie_cuda_span view(lie_cuda_span s,uint64_t bytes) {return (lie_cuda_span){s.data,bytes};}
static void step(const lie_cuda_logprob_keys_args *a,lie_cuda_logprob_pointwise_args *p,uint32_t op,uint32_t rows,uint32_t columns,uint32_t output) {
    *p=(lie_cuda_logprob_pointwise_args){.abi_version=1,.struct_bytes=sizeof(*p),.op=op,.rows=rows,.columns=columns,.stream=a->stream,.output=a->roles[output],.guard=a->guard};
}
lie_status lie_cuda_logprob_keys_program(const lie_cuda_logprob_keys_args *a,lie_cuda_logprob_pointwise_args p[14],lie_error *e) {
    if(!a || !p || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->stream)return fail(e,"Invalid original logprob-key ABI or queue");
    lie_cuda_logprob_keys_sizes z;lie_status r=lie_cuda_logprob_keys_plan(a->rows,a->columns,&z,e);if(r!=LIE_OK)return r;
    const uint32_t ops[]={LIE_LPOINT_BF16_F32,LIE_LPOINT_I32_I64,LIE_LPOINT_F32_EQ_ZERO,LIE_LPOINT_FILL_ZERO_I64,LIE_LPOINT_WHERE_I64,
        LIE_LPOINT_I64_LT_ZERO,LIE_LPOINT_I64_NOT,LIE_LPOINT_I64_XOR_SIGN,LIE_LPOINT_WHERE_I64,LIE_LPOINT_I64_SUB_SIGN,
        LIE_LPOINT_ARANGE_I64,LIE_LPOINT_I64_SHIFT32,LIE_LPOINT_I64_REVERSE_IDS,LIE_LPOINT_I64_OR_COLUMNS};
    for(uint32_t i=0;i<14;++i)step(a,p+i,ops[i],a->rows,a->columns,i);
    step(a,p+3,ops[3],1,1,LIE_LKEY_ZERO_SCALAR);
    step(a,p+10,ops[10],1,a->columns,LIE_LKEY_TOKEN_IDS);
    step(a,p+12,ops[12],1,a->columns,LIE_LKEY_REVERSE_IDS);
    p[0].inputs[0]=a->logits;p[1].inputs[0]=view(a->roles[LIE_LKEY_VALUES],z.bytes[LIE_LKEY_VALUES]);p[2].inputs[0]=a->roles[LIE_LKEY_VALUES];
    p[4].inputs[0]=a->roles[LIE_LKEY_ZERO_MASK];p[4].inputs[1]=a->roles[LIE_LKEY_ZERO_SCALAR];p[4].inputs[2]=a->roles[LIE_LKEY_RAW_BITS];p[4].broadcast[1]=LIE_LPOINT_SCALAR;
    p[5].inputs[0]=p[6].inputs[0]=p[7].inputs[0]=a->roles[LIE_LKEY_BITS];
    p[8].inputs[0]=a->roles[LIE_LKEY_NEGATIVE_MASK];p[8].inputs[1]=a->roles[LIE_LKEY_INVERTED];p[8].inputs[2]=a->roles[LIE_LKEY_XORED];
    p[9].inputs[0]=a->roles[LIE_LKEY_ORDER_PRE];p[11].inputs[0]=a->roles[LIE_LKEY_ORDERED];p[12].inputs[0]=a->roles[LIE_LKEY_TOKEN_IDS];
    p[13].inputs[0]=a->roles[LIE_LKEY_SHIFTED];p[13].inputs[1]=a->roles[LIE_LKEY_REVERSE_IDS];p[13].broadcast[1]=LIE_LPOINT_COLUMNS;
    return LIE_OK;
}
static int span(lie_cuda_span s,uint64_t n,uint32_t alignment) {
    uintptr_t at=(uintptr_t)s.data;return at && !(at%alignment) && n<=s.bytes && n<=SIZE_MAX && n<=UINTPTR_MAX-at;
}
static int overlap(lie_cuda_span a,uint64_t n,lie_cuda_span b,uint64_t m) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;return x<=y?y-x<n:x-y<m;
}
lie_status lie_cuda_logprob_keys_validate(const lie_cuda_logprob_keys_args *a,lie_cuda_logprob_keys_sizes *out,lie_error *e) {
    if(!a || !out)return fail(e,"Missing original logprob-key metadata");
    lie_cuda_logprob_keys_sizes z;lie_status r=lie_cuda_logprob_keys_plan(a->rows,a->columns,&z,e);if(r!=LIE_OK)return r;
    if(!span(a->logits,z.input_bytes,2) || !span(a->guard,4,4) || overlap(a->logits,z.input_bytes,a->guard,4))return fail(e,"Invalid original logprob-key source or guard");
    for(uint32_t i=0;i<LIE_LKEY_ROLES;++i) {
        uint32_t align=i==LIE_LKEY_VALUES?4:i==LIE_LKEY_ZERO_MASK || i==LIE_LKEY_NEGATIVE_MASK?1:8;
        if(!span(a->roles[i],z.bytes[i],align) || overlap(a->roles[i],z.bytes[i],a->logits,z.input_bytes) || overlap(a->roles[i],z.bytes[i],a->guard,4))
            return fail(e,"Invalid or overlapping original logprob-key role");
        for(uint32_t j=0;j<i;++j)if(z.first[i]<=z.last[j] && z.first[j]<=z.last[i] && overlap(a->roles[i],z.bytes[i],a->roles[j],z.bytes[j]))
            return fail(e,"Original logprob-key live roles alias");
    }
    lie_cuda_logprob_pointwise_args program[14];r=lie_cuda_logprob_keys_program(a,program,e);if(r!=LIE_OK)return r;
    for(uint32_t i=0;i<14;++i){lie_cuda_logprob_pointwise_sizes point;r=lie_cuda_logprob_pointwise_validate(program+i,&point,e);if(r!=LIE_OK)return r;}
    *out=z;return LIE_OK;
}
