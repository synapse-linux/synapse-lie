/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* TensorFold qwen4_exp/cuda/forward.py::compute at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788. LICENSE/NOTICE retained.
 * State, staging and fault publication remain outside this numerical chain. */
#include "lie/cuda_modelopt_compute.h"
#include <cuda_runtime_api.h>
#include <stdint.h>
#include <stdio.h>
static lie_status invalid(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static lie_cuda_modelopt_pending pending_from(const lie_cuda_modelopt_layer_args *a) {
    const lie_cuda_moe_args *r=a->weights->shared_face?&a->face_moe.route:&a->plain_moe.route;
    lie_cuda_modelopt_pending p={.rows=r->plan.rows,.slots=r->plan.slots,
        .bf16_pairs=r->plan.prefill,.stream=r->plan.stream,
        .y=r->pair_output,.weights=r->weights,.inject=a->mlp_hc.inject,
        .fault={(char*)r->plan.counts.data+8,4}};
    return p;
}
static lie_cuda_span moe_counts(const lie_cuda_modelopt_layer_args *a) {
    return a->weights->shared_face?a->face_moe.route.plan.counts:
        a->plain_moe.route.plan.counts;
}
lie_status lie_cuda_modelopt_compute_validate(const lie_cuda_modelopt_compute_args *a,lie_error *e) {
    const lie_qwen_mlx_config *cfg=a?lie_qwen_modelopt_text_weights_config(a->catalogue):NULL;
    if(!a || a->abi_version!=LIE_CUDA_MODELOPT_COMPUTE_ABI ||
       a->struct_bytes!=sizeof(*a) || !cfg ||
       cfg->quant_kind!=LIE_QWEN_QUANT_MODELOPT || !cfg->layers || !a->weights ||
       !a->weights->submitted || a->weights->failed || !a->weights->layer ||
       (cfg->ple_count && (!a->weights->ple || !a->weights->ple_scale)) ||
       !a->layer || !a->rows || a->layer_count!=cfg->layers ||
       a->weights->loaded_layers!=cfg->layers ||
       a->weights->loaded_ple!=cfg->ple_count ||
       a->weights->layer_capacity<cfg->layers ||
       a->weights->ple_capacity<cfg->ple_count ||
       a->embedding.rows!=a->rows || a->embedding.vocab!=a->weights->embedding.vocab ||
       a->embedding.dims!=a->weights->embedding.hidden ||
       a->embedding.copies!=cfg->hc_streams ||
       a->embedding.table.data!=a->weights->embedding.embedding.data ||
       a->finish.rows!=a->rows || a->finish.weights!=&a->weights->tail ||
       a->finish.h.data!=a->embedding.output.data ||
       a->finish.mixer.dims!=cfg->hidden ||
       a->finish.mixer.streams!=cfg->hc_streams ||
       a->finish.mixer.stream!=a->embedding.stream ||
       a->finish.pending)
        return invalid(e,"Invalid complete ModelOpt text compute binding");
    lie_cuda_modelopt_embedding_sizes es;
    lie_status s=lie_cuda_modelopt_embedding_validate(&a->embedding,&es,e);if(s!=LIE_OK)return s;
    uint32_t ple=0;
    for(uint32_t i=0;i<a->layer_count;++i) {
        const lie_cuda_modelopt_layer_args *layer=a->layer+i;
        const lie_qwen_modelopt_layer_view *view=lie_qwen_modelopt_text_weights_layer(a->catalogue,i);
        if(!view || layer->weights!=a->weights->layer+i ||
           layer->previous || layer->attn_hc.rows!=a->rows ||
           layer->attn_hc.dims!=cfg->hidden ||
           layer->attn_hc.streams!=cfg->hc_streams ||
           layer->attn_hc.stream!=a->embedding.stream ||
           layer->attn_hc.h.data!=a->embedding.output.data ||
           a->finish.prefill!=(layer->weights->kind==LIE_QWEN_LINEAR?
                layer->gdn.gdn.mode==LIE_GDN_PREFILL:layer->attn.prefill) ||
           layer->weights->kind!=view->kind ||
           layer->has_ple!=(view->ple_ordinal!=UINT32_MAX))
            return invalid(e,"ModelOpt compute layer differs from ordered catalogue");
        if(view->ple_ordinal!=UINT32_MAX) {
            if(view->ple_ordinal!=ple || ple>=cfg->ple_count ||
               layer->ple_weights!=a->weights->ple+ple ||
               layer->ple.ple.embedding_scale!=a->weights->ple_scale[ple])
                return invalid(e,"ModelOpt compute PLE differs from catalogue order");
            if(i) {
                lie_cuda_span previous=moe_counts(a->layer+i-1);
                if(layer->ple.ple.buffers[LIE_PLE_UPSTREAM_STATUS].data!=
                   (char*)previous.data+8)
                    return invalid(e,"ModelOpt PLE must inherit the previous MoE fault");
            }
            ++ple;
        }
        s=lie_cuda_modelopt_layer_forward_validate(layer,e);if(s!=LIE_OK)return s;
        lie_cuda_span counts=moe_counts(layer);
        uintptr_t at=(uintptr_t)counts.data;
        for(uint32_t j=0;j<i;++j) {
            uintptr_t prior=(uintptr_t)moe_counts(a->layer+j).data;
            if(at<prior+12 && prior<at+12)
                return invalid(e,"ModelOpt layers must retain distinct MoE fault cells");
        }
    }
    if(ple!=cfg->ple_count)return invalid(e,"ModelOpt compute omitted a configured PLE");
    lie_cuda_modelopt_finish_args finish=a->finish;
    lie_cuda_modelopt_pending previous=pending_from(a->layer+a->layer_count-1);
    finish.pending=&previous;
    return lie_cuda_modelopt_finish_validate(&finish,e);
}
lie_status lie_cuda_modelopt_compute_enqueue(const lie_cuda_modelopt_compute_args *a,lie_error *e) {
    lie_status s=lie_cuda_modelopt_compute_validate(a,e);if(s!=LIE_OK)return s;
    cudaError_t code=cudaMemsetAsync(a->embedding.status.data,0,4,(cudaStream_t)a->embedding.stream);
    if(code!=cudaSuccess) {
        if(e)snprintf(e->message,sizeof(e->message),"ModelOpt embedding status reset failed: %s",cudaGetErrorString(code));
        return LIE_BACKEND_FAILED;
    }
    if(a->layer[0].has_ple) {
        code=cudaMemsetAsync(a->layer[0].ple.ple.buffers[LIE_PLE_UPSTREAM_STATUS].data,
            0,4,(cudaStream_t)a->embedding.stream);
        if(code!=cudaSuccess) {
            if(e)snprintf(e->message,sizeof(e->message),
                "ModelOpt initial PLE status reset failed: %s",cudaGetErrorString(code));
            return LIE_BACKEND_FAILED;
        }
    }
    s=lie_cuda_modelopt_embedding_enqueue(&a->embedding,e);if(s!=LIE_OK)return s;
    lie_cuda_modelopt_pending previous={0},next={0};
    for(uint32_t i=0;i<a->layer_count;++i) {
        lie_cuda_modelopt_layer_args layer=a->layer[i];
        layer.previous=i?&previous:NULL;
        s=lie_cuda_modelopt_layer_forward_enqueue(&layer,&next,e);if(s!=LIE_OK)return s;
        previous=next;
    }
    lie_cuda_modelopt_finish_args finish=a->finish;
    finish.pending=&previous;
    return lie_cuda_modelopt_finish_enqueue(&finish,e);
}
