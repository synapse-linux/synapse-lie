/* SPDX-License-Identifier: MIT AND BSD-3-Clause */
/* Launch/counter translation from installed PyTorch DistributionTemplates.h,
 * SHA256 d554022b6e8b61880ca02c7b572d86ef266a649ca044c661384b89bc59bc9c78.
 * Keep third_party/PyTorch-HC-RNG-LICENSE. Checked C17 ABI: Synapse (MIT). */
#include "lie/cuda_hc_check_rng.h"
#include <limits.h>
#include <stdio.h>
static lie_status bad(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
lie_status lie_cuda_hc_check_rng_layout(const lie_cuda_hc_check_rng_args *a,lie_cuda_hc_check_rng_plan *p,lie_error *e) {
    if(!a || !p || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || a->kind>LIE_HC_CHECK_BIAS_BF16 ||
       !a->count || a->count>INT32_MAX || !a->multiprocessors || a->multiprocessors>65535 ||
       a->max_threads_per_multiprocessor<256 || a->max_threads_per_multiprocessor>65536 ||
       a->offset%4)return bad(e,"Invalid private HC CUDA RNG geometry or ABI");
    uint64_t blocks=(a->count+255)/256,limit=(uint64_t)a->multiprocessors*(a->max_threads_per_multiprocessor/256);
    if(blocks>limit)blocks=limit;
    uint32_t unroll=a->kind==LIE_HC_CHECK_WORDS?2:4;
    uint64_t increment=((a->count-1)/(256*blocks*unroll)+1)*4;
    if(increment>UINT64_MAX-a->offset)return bad(e,"Private HC CUDA RNG counter overflows");
    *p=(lie_cuda_hc_check_rng_plan){(uint32_t)blocks,unroll,
        a->count*(a->kind<=LIE_HC_CHECK_NORMAL_F32?4:2),increment,a->offset+increment};
    return LIE_OK;
}
lie_status lie_cuda_hc_check_rng_validate(const lie_cuda_hc_check_rng_args *a,lie_cuda_hc_check_rng_plan *p,lie_error *e) {
    lie_cuda_hc_check_rng_plan v;lie_status s=lie_cuda_hc_check_rng_layout(a,&v,e);if(s!=LIE_OK)return s;
    uintptr_t q=(uintptr_t)a->output.data;unsigned align=a->kind<=LIE_HC_CHECK_NORMAL_F32?4:2;
    if(!p || !a->stream || !q || q%align || a->output.bytes<v.output_bytes || v.output_bytes>SIZE_MAX ||
       v.output_bytes>UINTPTR_MAX-q)return bad(e,"Invalid private HC CUDA RNG output or stream");
    *p=v;return LIE_OK;
}
lie_status lie_cuda_hc_check_pack_validate(const lie_cuda_hc_check_pack_args *a,lie_error *e) {
    if(!a || a->abi_version!=1 || a->struct_bytes!=sizeof(*a) || !a->stream)
        return bad(e,"Invalid private HC packing ABI or stream");
    for(unsigned i=0;i<LIE_HC_CHECK_PACK_COUNT;++i) {
        uint64_t n=i%3?UINT64_C(204800):UINT64_C(1638400);uintptr_t p=(uintptr_t)a->buffers[i].data;
        if(!p || p%(i%3?2:4) || a->buffers[i].bytes<n || n>UINTPTR_MAX-p)
            return bad(e,"Invalid private HC packing span");
        for(unsigned j=0;j<i;++j) {
            uint64_t m=j%3?UINT64_C(204800):UINT64_C(1638400);uintptr_t q=(uintptr_t)a->buffers[j].data;
            if(p<q+m && q<p+n)return bad(e,"Private HC packing spans overlap");
        }
    }
    return LIE_OK;
}
