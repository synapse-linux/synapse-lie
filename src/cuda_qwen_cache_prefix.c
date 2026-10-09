/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* TensorFold State.copy_prefix at 17c73e189f5e6a5304cda7ea37f086f9c49b4788;
 * LICENSE/NOTICE retained. Shared C17 CUDA cache payload operation. */
#include "lie/cuda_qwen_cache_prefix.h"
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>
static lie_status fail(lie_error *e,lie_status s,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return s;
}
static int overlap(lie_cuda_span a,lie_cuda_span b) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    if(!x || !y || !a.bytes || !b.bytes)return 0;
    return x<=y?y-x<a.bytes:x-y<b.bytes;
}
lie_status lie_cuda_qwen_cache_prefix_enqueue(
    const lie_cuda_qwen_cache_prefix_args *a,lie_error *e) {
    if(!a || a->abi_version!=LIE_CUDA_QWEN_CACHE_PREFIX_ABI ||
       a->struct_bytes!=sizeof(*a) || !a->source_layout ||
       !a->destination_layout || !a->source || !a->destination ||
       a->source==a->destination || !a->stream || !a->index_ratio ||
       a->source_layout->attention_layers>LIE_QWEN_MLX_LAYERS ||
       a->source_layout->has_mtp>1 ||
       a->position>a->source_position ||
       a->position>a->destination_capacity ||
       a->mtp_length>a->source_mtp_length ||
       a->mtp_length>a->destination_capacity ||
       a->source_layout->attention_layers!=a->destination_layout->attention_layers ||
       a->source_layout->has_mtp!=a->destination_layout->has_mtp ||
       (a->mtp_length && !a->source_layout->has_mtp))
        return fail(e,LIE_INVALID,"Invalid shared CUDA cache-prefix geometry");
    if(a->source_layout->cache_planes[5].block_rows!=a->index_ratio)
        return fail(e,LIE_INVALID,"CUDA cache-prefix pool ratio differs");
    for(unsigned f=0;f<6;++f) {
        const lie_cache_plane *src=a->source_layout->cache_planes+f;
        const lie_cache_plane *dst=a->destination_layout->cache_planes+f;
        if(src->block_rows!=dst->block_rows ||
           src->element_bytes!=dst->element_bytes)
            return fail(e,LIE_INVALID,"CUDA cache-prefix planes differ");
    }
    uint32_t layers=a->source_layout->attention_layers+
        a->source_layout->has_mtp;
    for(unsigned pass=0;pass<2;++pass)for(uint32_t li=0;li<layers;++li) {
        uint32_t head=li==a->source_layout->attention_layers;
        uint32_t n=head?a->mtp_length:a->position;
        if(!n)continue;
        const lie_cuda_span *src=head?a->source->head_cache:a->source->cache[li];
        const lie_cuda_span *dst=head?a->destination->head_cache:a->destination->cache[li];
        for(unsigned f=0;f<6;++f) {
            const lie_cache_plane *plane=a->source_layout->cache_planes+f;
            if(!plane->block_rows)continue;
            uint32_t rows=f==5?n/a->index_ratio:n;
            uint64_t bytes=(uint64_t)rows*plane->element_bytes;
            if(!bytes)continue;
            if(!src[f].data || !dst[f].data || bytes>src[f].bytes ||
               bytes>dst[f].bytes || bytes>SIZE_MAX)
                return fail(e,LIE_INVALID,"CUDA cache-prefix copy exceeds or aliases a plane");
            for(unsigned g=0;g<6;++g) {
                if(overlap(dst[f],src[g]) ||
                   (f!=g && overlap(dst[f],dst[g])))
                    return fail(e,LIE_INVALID,"CUDA cache-prefix planes alias");
            }
            if(pass) {
                cudaError_t code=cudaMemcpyAsync(dst[f].data,src[f].data,
                    (size_t)bytes,cudaMemcpyDeviceToDevice,(cudaStream_t)a->stream);
                if(code!=cudaSuccess) {
                    if(e)snprintf(e->message,sizeof(e->message),
                        "CUDA cache-prefix copy failed: %s",cudaGetErrorString(code));
                    return LIE_BACKEND_FAILED;
                }
            }
        }
    }
    return LIE_OK;
}
