/* SPDX-License-Identifier: MIT */
#include "cuda_qwen_state_internal.h"
#include "lie/cuda_cache_extent.h"
#include <stdio.h>
#include <string.h>
static lie_status invalid(lie_error *e) { if(e)snprintf(e->message,sizeof(e->message),"Unsupported CUDA text-state geometry or capacity");return LIE_INVALID; }
static lie_qwen_region region(lie_qwen_state_layout *p,uint64_t bytes) {
    if(!bytes)return (lie_qwen_region){0};
    uint64_t at=(p->sizes.device_bytes+15u)&~UINT64_C(15);
    p->sizes.device_bytes=at+bytes;return (lie_qwen_region){at,bytes};
}
static lie_status layout(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,uint32_t reserve,uint32_t dynamic,lie_qwen_state_layout *out,lie_error *e) {
    if(!c || !o || !out || !c->layers || c->layers>LIE_QWEN_MLX_LAYERS || !c->hidden || c->hidden>65536 || c->hidden%512 ||
       !(c->hc_streams==1 || c->hc_streams==2 || c->hc_streams==4 || c->hc_streams==8) || !c->vocab || c->vocab>INT32_MAX ||
       !o->capacity || o->capacity>LIE_CUDA_CONTEXT_LOGICAL_MAX || reserve>LIE_CUDA_CACHE_RESERVE_MAX || !o->max_rows || o->max_rows>65535 || o->max_rows>o->capacity ||
       !(o->kv_bits==0 || o->kv_bits==4 || o->kv_bits==8) || o->rope_axes>1 || (dynamic && o->rope_axes) || c->ple_count>LIE_QWEN_MLX_PLE_LAYERS)return invalid(e);
    lie_cache_extent extent;lie_status r=lie_cache_extent_plan(o->capacity,reserve,0,4,&extent,e);if(r!=LIE_OK)return r;
    uint32_t capacity=extent.physical_positions;lie_qwen_state_layout p={.cache_capacity=capacity};
    p.position=region(&p,4);p.ids=region(&p,(uint64_t)o->max_rows*4);
    p.rope=region(&p,o->rope_axes?(uint64_t)capacity*12:0);
    p.sizes.device_bytes=(p.sizes.device_bytes+15u)&~UINT64_C(15);
    p.sizes.control_bytes=p.sizes.device_bytes;
    for(unsigned i=0;i<c->layers;++i) {
        lie_qwen_state_layer_layout *l=&p.layer[i];uint64_t before=p.sizes.device_bytes;
        if(c->layer_types[i]==LIE_QWEN_LINEAR) {
            if(!((c->key_heads==8 && c->value_heads==24) || (c->key_heads==16 && c->value_heads==48)) ||
               c->key_dim!=128 || c->value_dim!=128 || c->conv_kernel!=4)return invalid(e);
            for(unsigned j=0;j<2;++j) { l->recurrent[j]=region(&p,(uint64_t)c->value_heads*128*128*4);l->convolution[j]=region(&p,(uint64_t)3*(2*c->key_heads+c->value_heads)*128*2); }
            p.sizes.recurrent_bytes+=p.sizes.device_bytes-before;++p.sizes.linear_layers;
        } else if(c->layer_types[i]==LIE_QWEN_ATTENTION) {
            if(c->heads!=24 || c->kv_heads!=2 || c->head_dim!=256 || c->index_heads!=4 || c->index_kv_heads!=1 ||
               c->index_dim!=128 || c->index_ratio!=4 || c->index_budget!=2048 || c->rotary_dim!=64)return invalid(e);
            if(!dynamic) {
                l->k=region(&p,(uint64_t)capacity*512*(o->kv_bits?o->kv_bits:16)/8);l->v=region(&p,l->k.bytes);
                /* KVCache allocates one zeroed F16 dummy scale per K/V plane
                 * even for BF16; numerical descriptors keep those hidden. */
                l->k_scales=region(&p,o->kv_bits?(uint64_t)capacity*32:2);l->v_scales=region(&p,l->k_scales.bytes);
                l->index_keys=region(&p,(uint64_t)capacity*256);l->pooled=region(&p,((uint64_t)capacity+3)/4*256);
            }
            p.sizes.cache_bytes+=p.sizes.device_bytes-before;++p.sizes.attention_layers;
        } else return invalid(e);
    }
    if(c->ple_count) {
        if(c->ngram_size<2 || c->ngram_size>LIE_QWEN_NGRAM_MAX || c->ple_eos>=c->vocab || !c->ple_kernel || c->ple_kernel>32)return invalid(e);
        for(unsigned i=0;i<c->ple_count;++i) {
            if(c->ple_layers[i]>=c->layers || (i && c->ple_layers[i]<=c->ple_layers[i-1]))return invalid(e);
            uint64_t before=p.sizes.device_bytes,n=(uint64_t)(c->ple_kernel-1)*c->ngram_size*c->hc_streams*c->hidden*2;
            for(unsigned j=0;j<2;++j)p.tail[i][j]=region(&p,n);
            p.sizes.ple_bytes+=p.sizes.device_bytes-before;
        }
    }
    p.sizes.ple_layers=c->ple_count;p.sizes.pinned_bytes=8+(uint64_t)o->max_rows*4;
    /* Bounded geometry above keeps every product and sum below UINT64_MAX. */
    if(p.sizes.device_bytes>SIZE_MAX || p.sizes.pinned_bytes>SIZE_MAX)return invalid(e);
    *out=p;return LIE_OK;
}
lie_status lie_cuda_qwen_state_layout_reserved(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,uint32_t reserve,lie_qwen_state_layout *out,lie_error *e) {
    return layout(c,o,reserve,0,out,e);
}
lie_status lie_cuda_qwen_state_layout_dynamic(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,uint32_t reserve,lie_qwen_state_layout *out,lie_error *e) {
    return layout(c,o,reserve,1,out,e);
}
lie_status lie_qwen_cache_geometry(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,uint32_t limit,
    lie_cache_storage_options *storage,lie_cache_plane planes[6],lie_cache_pool_options *pool,uint64_t *metadata,lie_error *e) {
    uint32_t n=0;for(uint32_t i=0;i<c->layers;++i)if(c->layer_types[i]==LIE_QWEN_ATTENTION)++n;
    if(!n || !storage || !planes || !pool || !metadata)return invalid(e);
    /* Original State owns one head cache whenever the loaded model contains
     * an MTP head, including the AR-only profile. This is physical storage,
     * not an MTP forward capability or an accounting-only adjustment. */
    n+=(c->mtp_layers!=0);
    /* Actual frozen Python3.12 retirement K,V,KS,VS; scalar BF16 scales are
     * zero-initialized on every resize and are not copied. */
    planes[0]=(lie_cache_plane){o->kv_bits?64*o->kv_bits:1024,1,0,0};planes[1]=(lie_cache_plane){planes[0].element_bytes,1,0,1};
    planes[2]=(lie_cache_plane){o->kv_bits?32:2,o->kv_bits?1:0,0,2};planes[3]=(lie_cache_plane){planes[2].element_bytes,planes[2].block_rows,0,3};
    planes[4]=(lie_cache_plane){256,1,1,0};planes[5]=(lie_cache_plane){256,4,2,0};
    *storage=(lie_cache_storage_options){1,sizeof(*storage),n,6,limit,256,8192,UINT64_MAX};
    lie_cache_storage_plan z;lie_status r=lie_cache_storage_layout(storage,planes,0,limit,0,&z,e);if(r!=LIE_OK)return r;
    storage->budget_bytes=z.admitted_peak_bytes;
    /* Conservative fixed maximum for native pool rounding/split overhead;
     * not an allocation nor a physical memory-parity or fit claim. */
    uint64_t allowance=z.admitted_peak_bytes+UINT64_C(20971520)*(6u*n+6u);
    *pool=(lie_cache_pool_options){1,sizeof(*pool),18u*n+16u,12u*n+16u,allowance};
    uint64_t p;r=lie_cache_pool_metadata(pool,&p,e);if(r!=LIE_OK)return r;*metadata=z.metadata_bytes+p;return LIE_OK;
}
lie_status lie_cuda_qwen_state_plan_dynamic_reserved(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,uint32_t reserve,lie_cuda_qwen_state_sizes *out,lie_error *e) {
    if(!out)return invalid(e);
    lie_qwen_state_layout p;lie_status r=layout(c,o,reserve,1,&p,e);if(r!=LIE_OK)return r;
    lie_cache_storage_options storage;lie_cache_plane planes[6];lie_cache_pool_options pool;uint64_t metadata;
    r=lie_qwen_cache_geometry(c,o,p.cache_capacity,&storage,planes,&pool,&metadata,e);if(r!=LIE_OK)return r;
    p.sizes.cache_bytes=pool.budget_bytes;p.sizes.device_bytes+=pool.budget_bytes;p.sizes.metadata_bytes=sizeof(lie_cuda_qwen_state)+metadata;
    if(p.sizes.device_bytes>SIZE_MAX || p.sizes.metadata_bytes>SIZE_MAX)return invalid(e);
    *out=p.sizes;return LIE_OK;
}
lie_status lie_cuda_qwen_state_plan_reserved(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,uint32_t reserve,lie_cuda_qwen_state_sizes *out,lie_error *e) {
    if(!out)return invalid(e);
    lie_qwen_state_layout p;lie_status s=lie_cuda_qwen_state_layout_reserved(c,o,reserve,&p,e);
    if(s==LIE_OK) { p.sizes.metadata_bytes=sizeof(lie_cuda_qwen_state);*out=p.sizes; }return s;
}
lie_status lie_cuda_qwen_state_layout(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,lie_qwen_state_layout *out,lie_error *e) {
    return lie_cuda_qwen_state_layout_reserved(c,o,0,out,e);
}
lie_status lie_cuda_qwen_state_plan(const lie_qwen_mlx_config *c,const lie_cuda_qwen_state_options *o,lie_cuda_qwen_state_sizes *out,lie_error *e) {
    return lie_cuda_qwen_state_plan_reserved(c,o,0,out,e);
}
