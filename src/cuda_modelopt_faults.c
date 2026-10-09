/* SPDX-License-Identifier: MIT */
/* LIE completion/fault boundary around pinned TensorFold ModelOpt arithmetic. */
#include "lie/cuda_modelopt_faults.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
static lie_status bad(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static lie_status add(lie_cuda_status_collect_args *out,lie_cuda_span span,
    uint32_t count,lie_error *e) {
    uintptr_t p=(uintptr_t)span.data;
    if(!out->host_sources || out->count>=out->capacity || !p || p%4 ||
       !count || (uint64_t)count*4>span.bytes ||
       (uint64_t)count*4>UINTPTR_MAX-p)
        return bad(e,"ModelOpt fault descriptor capacity or status span is invalid");
    out->host_sources[out->count++]=(lie_cuda_status_source){(const uint32_t*)span.data,count};
    return LIE_OK;
}
static int by_address(const void *left,const void *right) {
    uintptr_t a=(uintptr_t)((const lie_cuda_status_source*)left)->words;
    uintptr_t b=(uintptr_t)((const lie_cuda_status_source*)right)->words;
    return (a>b)-(a<b);
}
lie_status lie_cuda_modelopt_faults_capacity(const lie_qwen_modelopt_text_weights *catalogue,
    uint32_t *out,lie_error *e) {
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(catalogue);
    if(!out || !cfg || cfg->quant_kind!=LIE_QWEN_QUANT_MODELOPT ||
       !cfg->layers || cfg->layers>LIE_QWEN_MLX_LAYERS)
        return bad(e,"Invalid ModelOpt fault descriptor catalogue");
    uint64_t count=2u+(uint64_t)cfg->layers+4u*cfg->ple_count;
    for(uint32_t i=0;i<cfg->layers;++i)
        if(cfg->layer_types[i]==LIE_QWEN_ATTENTION)count+=8;
    if(count>4096)return bad(e,"ModelOpt fault descriptors exceed collector limit");
    *out=(uint32_t)count;
    return LIE_OK;
}
lie_status lie_cuda_modelopt_faults_prepare(const lie_cuda_modelopt_compute_args *compute,
    lie_cuda_status_collect_args *out,lie_error *e) {
    if(!out || !compute || out->stream!=compute->embedding.stream ||
       out->capacity<=compute->layer_count || !out->host_sources)
        return bad(e,"ModelOpt fault collector differs from the compute queue or layer count");
    lie_status s=lie_cuda_modelopt_compute_validate(compute,e);if(s!=LIE_OK)return s;
    out->count=0;
#define ADD(span,words) do {s=add(out,(span),(words),e);if(s!=LIE_OK)return s;} while(0)
    ADD(compute->embedding.status,1);
    for(uint32_t i=0;i<compute->layer_count;++i) {
        const lie_cuda_modelopt_layer_args *layer=compute->layer+i;
        if(layer->has_ple) {
            const lie_cuda_span *p=layer->ple.ple.buffers;
            /* At layer zero the upstream word is reset to zero. Later it is
             * the previous layer's MoE cell, already listed below. */
            ADD(p[LIE_PLE_EMBED_STATUS],1);
            ADD(p[LIE_PLE_GATE_STATUS],1);
            ADD(p[LIE_PLE_STATUS],1);
        }
        if(layer->weights->kind==LIE_QWEN_ATTENTION) {
            const lie_cuda_modelopt_attn_args *a=&layer->attn;
            ADD(a->prep.status,1);
            ADD(a->index.pool_status,1);
            if(a->tile_rows) {
                ADD(((lie_cuda_span){(char*)a->tile_control.data+4,4}),1);
            } else {
                ADD(a->index.row_status,a->index.rows);
                ADD(a->selection.status,a->selection.rows);
                ADD(a->attention.plan_status,a->attention.rows);
                ADD(a->attention.chunk_status,a->attention.rows);
            }
            ADD(a->attention.status,1);
            ADD(a->gate.status,1);
        }
        const lie_cuda_moe_args *route=layer->weights->shared_face?
            &layer->face_moe.route:&layer->plain_moe.route;
        ADD(((lie_cuda_span){(char*)route->plan.counts.data+8,4}),1);
    }
    if(compute->finish.prefill && compute->finish.end_count>1)
        ADD(compute->finish.gather_status,1);
#undef ADD
    /* These are retained producer statuses, not scratch that can be reused
     * across decoder layers. Otherwise a later reset could erase an earlier
     * failure before the final collector reads it. The one intentional PLE
     * upstream alias was omitted above. */
    qsort(out->host_sources,out->count,sizeof(*out->host_sources),by_address);
    for(uint32_t i=1;i<out->count;++i) {
        uintptr_t prior=(uintptr_t)out->host_sources[i-1].words;
        uintptr_t next=(uintptr_t)out->host_sources[i].words;
        if(next-prior<(uint64_t)out->host_sources[i-1].count*4)
            return bad(e,"ModelOpt decoder status cells overlap or are reused");
    }
    return lie_cuda_status_collect_validate(out,e);
}
