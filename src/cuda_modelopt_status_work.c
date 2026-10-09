/* SPDX-License-Identifier: MIT */
/* Durable ModelOpt status layout over the shared C17 GPU scratch owner. */
#include "lie/cuda_modelopt_status_work.h"
#include <stdint.h>
#include <stdio.h>
static lie_status bad(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static lie_cuda_span slice(lie_cuda_span owner,uint64_t at,uint64_t bytes) {
    uintptr_t p=(uintptr_t)owner.data;
    if(!p || at>owner.bytes || bytes>owner.bytes-at || at>UINTPTR_MAX-p)
        return (lie_cuda_span){0};
    return (lie_cuda_span){(char*)owner.data+at,bytes};
}
lie_status lie_cuda_modelopt_status_work_borrow(
    const lie_qwen_modelopt_text_weights *catalogue,const lie_cuda_modelopt_scratch_view *scratch,
    lie_cuda_modelopt_attn_work *attention,uint32_t attention_capacity,
    lie_cuda_span *ple_status,uint32_t ple_status_capacity,lie_error *e) {
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(catalogue);
    if(!cfg || !scratch || !scratch->layout ||
       scratch->layout->options.abi_version!=LIE_CUDA_MODELOPT_SCRATCH_ABI ||
       !scratch->stream || !scratch->layout->options.rows ||
       scratch->layout->options.prefill>1 ||
       cfg->quant_kind!=LIE_QWEN_QUANT_MODELOPT ||
       cfg->layers>LIE_QWEN_MLX_LAYERS)
        return bad(e,"Invalid ModelOpt status scratch or catalogue");
    uint32_t n_attention=0;
    for(uint32_t i=0;i<cfg->layers;++i)
        n_attention+=cfg->layer_types[i]==LIE_QWEN_ATTENTION;
    if((n_attention && !attention) || attention_capacity<n_attention ||
       (cfg->ple_count && !ple_status) ||
       (uint64_t)ple_status_capacity<4ull*cfg->ple_count)
        return bad(e,"ModelOpt status metadata capacity is too small");
    uint64_t tile=scratch->layout->options.prefill?
        (scratch->layout->options.rows<256?scratch->layout->options.rows:256):
        scratch->layout->options.rows;
    uint64_t stride=24+16*tile;
    uint64_t total=(uint64_t)cfg->ple_count*16+(uint64_t)n_attention*stride;
    lie_cuda_span owner=scratch->span[LIE_MODELOPT_SCRATCH_FAULT_WORK];
    if(scratch->layout->bytes[LIE_MODELOPT_SCRATCH_FAULT_WORK]!=total ||
       owner.bytes<total || (total && (!owner.data || (uintptr_t)owner.data%8)) ||
       scratch->layout->bytes[LIE_MODELOPT_SCRATCH_MOE_COUNTS]!=(uint64_t)cfg->layers*16)
        return bad(e,"ModelOpt status allocation differs from the decoder plan");
    for(uint32_t i=0;i<cfg->ple_count;++i)
        for(uint32_t j=0;j<4;++j)
            ple_status[4*i+j]=slice(owner,(uint64_t)i*16+j*4,4);
    uint64_t start=(uint64_t)cfg->ple_count*16;
    for(uint32_t i=0;i<n_attention;++i) {
        uint64_t at=start+(uint64_t)i*stride;
        lie_cuda_modelopt_attn_work a={0};
        a.prep=slice(owner,at,4);at+=4;
        a.pool=slice(owner,at,4);at+=4;
        a.row=slice(owner,at,tile*4);at+=tile*4;
        a.selection=slice(owner,at,tile*4);at+=tile*4;
        a.plan=slice(owner,at,tile*4);at+=tile*4;
        a.chunk=slice(owner,at,tile*4);at+=tile*4;
        a.attention=slice(owner,at,4);at+=4;
        a.gate=slice(owner,at,4);at+=4;
        if(scratch->layout->options.prefill)a.tile_control=slice(owner,at,8);
        attention[i]=a;
    }
    return LIE_OK;
}
