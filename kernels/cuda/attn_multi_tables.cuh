// SPDX-License-Identifier: MIT AND Apache-2.0
// attn_multi table addressing: TensorFold17c73e189f5e6a5304cda7ea37f086f9c49b4788.
// Preserve third_party/tensorfold-v061-path/{LICENSE,NOTICE}. C loan guards MIT.
#ifndef LIE_CUDA_ATTN_MULTI_TABLES_CUH
#define LIE_CUDA_ATTN_MULTI_TABLES_CUH
#include "lie/cuda_attn_multi.h"
struct lie_attn_multi_device {
    unsigned streams;
    const int *posr,*sid,*first,*counts;
    const long long *caches;
    const unsigned *pool_status;
};
static inline lie_attn_multi_device lie_attn_multi_device_view(const lie_cuda_attn_multi_args *a) {
    unsigned n=a->tables.streams,rows=a->prep.rows;
    const int *ints=(const int*)a->device_ints.data;
    return {n,ints,ints+rows,ints+2*rows,ints+2*rows+n,
        (const long long*)a->device_pointers.data+(size_t)a->layer*6*n,
        (const unsigned*)a->index.pool_status.data};
}
__device__ __forceinline__ void *lie_attn_cache(lie_attn_multi_device m,unsigned s,unsigned field) {
    return (void*)(uintptr_t)m.caches[(size_t)field*m.streams+s];
}
#endif
