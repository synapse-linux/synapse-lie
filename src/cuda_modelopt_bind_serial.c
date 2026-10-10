/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* TensorFold v0.6.1 qwen4_exp/cuda/forward.py::compute/layer_forward at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788. LICENSE/NOTICE retained.
 * Descriptor/resource ownership is LIE C17; numerical kernels stay on CUDA. */
#include "lie/cuda_modelopt_bind.h"
#include "lie/cuda_modelopt_status_work.h"
#include <stdint.h>
#include <stdio.h>

static lie_status bad(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static lie_cuda_span cut_slice(lie_cuda_span span,uint64_t offset,uint64_t bytes) {
    if(!span.data || offset>span.bytes || bytes>span.bytes-offset ||
       offset>UINTPTR_MAX-(uintptr_t)span.data)
        return (lie_cuda_span){0};
    return (lie_cuda_span){(char*)span.data+offset,bytes};
}
static lie_cuda_span counts_cell(lie_cuda_span owner,uint32_t layer) {
    uint64_t at=(uint64_t)layer*16;
    if(!owner.data || at>owner.bytes || 16>owner.bytes-at ||
       at>UINTPTR_MAX-(uintptr_t)owner.data)
        return (lie_cuda_span){0};
    return (lie_cuda_span){(char*)owner.data+at,16};
}
lie_status lie_cuda_modelopt_bind_serial_compute(
    const lie_qwen_modelopt_text_weights *catalogue,
    const lie_cuda_modelopt_text_weights *weights,
    const lie_cuda_modelopt_serial_bind *resources,
    lie_cuda_modelopt_layer_args *layers,uint32_t layer_capacity,
    lie_cuda_modelopt_compute_args *out,lie_error *e) {
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(catalogue);
    if(!cfg || !weights || !resources || !resources->state_layout ||
       !resources->state || !resources->buffers || !resources->buffers->layout ||
       !resources->scratch ||
       !resources->gdn_launch || !resources->moe_launches || !layers || !out ||
       !cfg->layers || cfg->layers>LIE_QWEN_MLX_LAYERS ||
       layer_capacity<cfg->layers || !resources->rows ||
       resources->rows>resources->buffers->layout->options.rows ||
       (resources->cut_row &&
           (!resources->buffers->layout->options.prefill ||
            resources->cut_row>=resources->rows ||
            !resources->cut_rec.data || !resources->cut_conv.data)) ||
       (!resources->cut_row &&
           (resources->cut_rec.data || resources->cut_conv.data)) ||
       resources->position>resources->buffers->layout->options.capacity ||
       resources->rows>resources->buffers->layout->options.capacity-resources->position ||
       (!resources->buffers->layout->options.prefill && resources->context &&
           resources->context<resources->position+resources->rows) ||
       (resources->state_layout->linear_layers &&
           resources->buffers->layout->options.prefill &&
           (!resources->shift_launch || !resources->cur ||
            resources->cur!=resources->state->cur)) ||
       resources->state_layout->attention_layers>cfg->layers ||
       cfg->ple_count>cfg->layers)
        return bad(e,"Incomplete ModelOpt serial compute resources");
    const lie_cuda_qwen_buffers_view *b=resources->buffers;
    const lie_cuda_modelopt_scratch_view *scratch=resources->scratch;
    uint32_t actual_end=resources->position+resources->rows;
    uint32_t attention_context=b->layout->options.prefill?actual_end:
        resources->context?resources->context:actual_end;
    if(!b->stream || !scratch->layout || b->stream!=scratch->stream ||
       b->layout->options.world!=1 || cfg->quant_kind!=LIE_QWEN_QUANT_MODELOPT ||
       !weights->inv_freq.data)
        return bad(e,"ModelOpt serial compute geometry differs from resources");
    lie_cuda_span h=b->tensors[LIE_QWB_H],pss=b->tensors[LIE_QWB_PSS];
    lie_cuda_modelopt_attn_work attention[LIE_QWEN_MLX_LAYERS];
    lie_cuda_span ple_status[4*LIE_QWEN_MLX_LAYERS];
    lie_cuda_modelopt_gdn_prefill_work gdn_prefill={
        .q=scratch->span[LIE_MODELOPT_SCRATCH_GDN_Q],
        .k=scratch->span[LIE_MODELOPT_SCRATCH_GDN_K],
        .v=scratch->span[LIE_MODELOPT_SCRATCH_GDN_V],
        .g=scratch->span[LIE_MODELOPT_SCRATCH_GDN_G],
        .beta=scratch->span[LIE_MODELOPT_SCRATCH_GDN_BETA],
        .y=scratch->span[LIE_MODELOPT_SCRATCH_GDN_Y],
        .cur=resources->cur};
    lie_status status=lie_cuda_modelopt_status_work_borrow(catalogue,scratch,
        attention,LIE_QWEN_MLX_LAYERS,ple_status,4*LIE_QWEN_MLX_LAYERS,e);
    if(status!=LIE_OK)return status;
    uint32_t ple=0,attn=0;
    float epsilon=(float)cfg->rms_epsilon;
    for(uint32_t i=0;i<cfg->layers;++i) {
        const lie_qwen_modelopt_layer_view *host=lie_qwen_modelopt_text_weights_layer(catalogue,i);
        if(!host || !weights->layer || i>=weights->loaded_layers ||
           host->kind!=weights->layer[i].kind)
            return bad(e,"ModelOpt serial decoder order differs from resident weights");
        lie_cuda_modelopt_layer_args a={.abi_version=LIE_CUDA_MODELOPT_LAYER_ABI,
            .struct_bytes=sizeof(a),.weights=weights->layer+i};
        lie_status s=lie_cuda_modelopt_bind_hc(b,scratch,&a.weights->hc[0],
            resources->rows,LIE_MODELOPT_HC_ATTENTION,h,pss,epsilon,&a.attn_hc,e);
        if(s!=LIE_OK)return s;
        s=lie_cuda_modelopt_bind_hc(b,scratch,&a.weights->hc[1],
            resources->rows,LIE_MODELOPT_HC_MLP,h,pss,epsilon,&a.mlp_hc,e);
        if(s!=LIE_OK)return s;
        if(host->ple_ordinal!=UINT32_MAX) {
            if(host->ple_ordinal!=ple || ple>=cfg->ple_count ||
               ple>=weights->loaded_ple || !weights->ple || !weights->ple_scale)
                return bad(e,"ModelOpt serial PLE order differs from resident weights");
            const lie_qwen_modelopt_ple_view *view=lie_qwen_modelopt_text_weights_ple(catalogue,ple);
            a.has_ple=1;a.ple_weights=weights->ple+ple;
            lie_cuda_span status[4];
            for(uint32_t j=0;j<4;++j)status[j]=ple_status[4*ple+j];
            if(i) {
                const lie_cuda_moe_args *prior=layers[i-1].weights->shared_face?
                    &layers[i-1].face_moe.route:&layers[i-1].plain_moe.route;
                status[0]=(lie_cuda_span){(char*)prior->plan.counts.data+8,4};
            }
            s=lie_cuda_modelopt_bind_ple(b,scratch,cfg,view,a.ple_weights,
                resources->rows,weights->ple_scale[ple],resources->state->ple_tail,
                status,&a.ple,e);
            if(s!=LIE_OK)return s;
            ++ple;
        }
        if(host->kind==LIE_QWEN_LINEAR) {
            lie_cuda_modelopt_gdn_prefill_work work=gdn_prefill;
            if(resources->cut_row) {
                uint32_t linear=resources->state_layout->linear_index[i];
                uint64_t rec=(uint64_t)cfg->value_heads*128*128*4;
                uint64_t conv=(uint64_t)3*(2*cfg->key_heads+cfg->value_heads)*128*2;
                work.cut_row=resources->cut_row;
                work.cut_rec=cut_slice(resources->cut_rec,(uint64_t)linear*rec,rec);
                work.cut_conv=cut_slice(resources->cut_conv,(uint64_t)linear*conv,conv);
                if(!work.cut_rec.data || !work.cut_conv.data)
                    return bad(e,"ModelOpt kept point has incomplete GDN State storage");
            }
            s=b->layout->options.prefill?
                lie_cuda_modelopt_bind_serial_prefill_gdn(b,scratch,cfg,
                    resources->state_layout,resources->state,&a.weights->branch,
                    i,resources->rows,resources->gdn_launch,resources->shift_launch,
                    &work,
                    &a.gdn,e):
                lie_cuda_modelopt_bind_serial_gdn(b,scratch,cfg,
                    resources->state_layout,resources->state,&a.weights->branch,
                    i,resources->rows,resources->gdn_launch,&a.gdn,e);
        } else if(host->kind==LIE_QWEN_ATTENTION) {
            s=lie_cuda_modelopt_bind_serial_text_attention(b,scratch,cfg,
                resources->state_layout,resources->state,&a.weights->branch,
                weights->inv_freq,i,resources->rows,attention_context,
                resources->kv_bits,attention+attn,&a.attn,e);
            ++attn;
        } else return bad(e,"ModelOpt serial decoder has an unsupported branch");
        if(s!=LIE_OK)return s;
        lie_cuda_span counts=counts_cell(scratch->span[LIE_MODELOPT_SCRATCH_MOE_COUNTS],i);
        if(!counts.data)return bad(e,"ModelOpt layer has no persistent MoE fault cell");
        if(a.weights->shared_face)
            s=lie_cuda_modelopt_bind_face_moe(b,scratch,&a.weights->moe.face,
                resources->rows,0.f,counts,resources->moe_launches,&a.face_moe,e);
        else s=lie_cuda_modelopt_bind_plain_moe(b,scratch,&a.weights->moe.plain,
                resources->rows,0.f,counts,resources->moe_launches,&a.plain_moe,e);
        if(s!=LIE_OK)return s;
        layers[i]=a;
    }
    if(ple!=cfg->ple_count || attn!=resources->state_layout->attention_layers)
        return bad(e,"ModelOpt serial decoder omitted a State or PLE branch");
    lie_cuda_modelopt_compute_args result;
    lie_status s=lie_cuda_modelopt_bind_compute(catalogue,weights,b,scratch,
        layers,resources->rows,resources->end_count,resources->last,
        resources->logits,epsilon,&result,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_compute_validate(&result,e);
    if(s==LIE_OK)*out=result;
    return s;
}
