/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* TensorFold v0.6.1 qwen4_exp/cuda/forward.py::commit at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788; LICENSE/NOTICE retained.
 * LIE C17 owns State loans, queue order and partial-failure policy. */
#include "lie/cuda_modelopt_commit.h"
#include <stdint.h>
#include <stdio.h>

static lie_status bad(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static lie_cuda_gdn_args replay(const lie_cuda_modelopt_layer_args *layer,uint32_t keep) {
    lie_cuda_gdn_args a=layer->gdn.gdn;
    a.mode=LIE_GDN_REPLAY;a.rows=keep;
    for(uint32_t i=0;i<LIE_GDN_BUFFER_COUNT;++i)
        if(i!=LIE_GDN_STATE_IN && i!=LIE_GDN_STATE_OUT &&
           i!=LIE_GDN_K && i!=LIE_GDN_V &&
           i!=LIE_GDN_G && i!=LIE_GDN_BETA)
            a.buffers[i]=(lie_cuda_span){0};
    return a;
}
static lie_cuda_window_shift_serial_args shift(const lie_cuda_modelopt_commit_args *a,
    const lie_qwen_mlx_config *cfg,uint32_t ple) {
    const lie_cuda_qwen_buffers_view *b=a->buffers;
    uint32_t channels=ple?cfg->hidden*cfg->hc_streams:
        (2*cfg->key_heads+cfg->value_heads)*128;
    uint32_t stride=ple?channels:b->layout->projection_width;
    return (lie_cuda_window_shift_serial_args){
        .abi_version=LIE_CUDA_WINDOW_SHIFT_ABI,
        .struct_bytes=sizeof(lie_cuda_window_shift_serial_args),
        .layers=ple?1:a->layout->linear_layers,
        .rows=a->compute->rows,.max_rows=b->layout->options.rows,
        .keep=a->keep,.channels=channels,
        .taps=ple?(cfg->ple_kernel-1)*cfg->ngram_size:3,
        .row_stride=stride,
        .layer_stride=(uint64_t)b->layout->options.rows*stride,
        .launch=a->shift_launch,.stream=b->stream,
        .old=ple?a->state->ple_tail:a->state->conv,
        .new_rows=b->tensors[ple?LIE_QWB_PLE_NROW:LIE_QWB_PROJ]};
}
lie_status lie_cuda_modelopt_serial_commit_validate(const lie_cuda_modelopt_commit_args *a,lie_error *e) {
    const lie_cuda_modelopt_compute_args *c=a?a->compute:NULL;
    const lie_qwen_mlx_config *cfg=c?lie_qwen_modelopt_text_weights_config(c->catalogue):NULL;
    if(!a || a->abi_version!=LIE_CUDA_MODELOPT_COMMIT_ABI ||
       a->struct_bytes!=sizeof(*a) || !c || !cfg ||
       cfg->quant_kind!=LIE_QWEN_QUANT_MODELOPT ||
       !cfg->layers || cfg->layers>LIE_QWEN_MLX_LAYERS ||
       !c->weights || !c->weights->layer ||
       c->weights->loaded_layers<cfg->layers ||
       !c->layer || c->layer_count!=cfg->layers ||
       !c->rows || c->finish.prefill>1 || !a->keep || a->keep>c->rows ||
       (c->finish.prefill && a->keep!=c->rows) ||
       !a->layout || !a->state || !a->buffers || !a->buffers->layout ||
       !a->buffers->stream || a->buffers->stream!=c->embedding.stream ||
       a->buffers->layout->options.prefill!=c->finish.prefill ||
       a->buffers->layout->options.world!=1 ||
       c->rows>a->buffers->layout->options.rows ||
       c->embedding.ids.data!=a->buffers->tensors[LIE_QWB_IDS].data ||
       c->embedding.output.data!=a->buffers->tensors[LIE_QWB_H].data ||
       !a->cur || a->cur!=a->state->cur || !a->position ||
       *a->position>a->buffers->layout->options.capacity ||
       a->keep>a->buffers->layout->options.capacity-*a->position ||
       !a->state->pos.data || a->state->pos.bytes<4 ||
       (uintptr_t)a->state->pos.data%4 ||
       (cfg->ple_count && (!cfg->ngram_size || !cfg->ple_kernel ||
           (uint64_t)(cfg->ple_kernel-1)*cfg->ngram_size>UINT32_MAX ||
           !a->history || !a->tokens ||
           a->history!=a->state->history ||
           a->layout->history_rows!=cfg->ngram_size-1)))
        return bad(e,"Invalid ModelOpt serial commit State, window or accepted prefix");
    uint32_t linear=0,attention=0;
    for(uint32_t i=0;i<cfg->layers;++i) {
        const lie_cuda_modelopt_layer_args *layer=c->layer+i;
        if(!layer->weights || layer->weights!=c->weights->layer+i ||
           layer->weights->kind!=cfg->layer_types[i])
            return bad(e,"ModelOpt commit decoder order differs from resident State");
        if(cfg->layer_types[i]==LIE_QWEN_LINEAR) {
            if(linear>=a->layout->linear_layers ||
               a->layout->linear_index[i]!=linear ||
               a->cur[linear]>1 || layer->gdn.gdn.rows!=c->rows ||
               layer->gdn.gdn.stream!=a->buffers->stream ||
               layer->gdn.gdn.mode!=(c->finish.prefill?LIE_GDN_PREFILL:LIE_GDN_DECODE))
                return bad(e,"ModelOpt commit GDN State differs from completed forward");
            if(c->finish.prefill) {
                if(layer->gdn.cur!=a->cur || layer->gdn.cur_index!=linear ||
                   a->cur[linear]!=(layer->gdn.cur_expected^(layer->gdn.cut.row?0u:1u)))
                    return bad(e,"ModelOpt prompt GDN State has not advanced");
            } else if(a->keep<c->rows) {
                lie_cuda_gdn_args r=replay(layer,a->keep);
                lie_cuda_gdn_sizes z;
                lie_status s=lie_cuda_gdn_serial_validate(&r,&z,e);
                if(s!=LIE_OK)return s;
            }
            ++linear;
        } else if(cfg->layer_types[i]==LIE_QWEN_ATTENTION)++attention;
        else return bad(e,"ModelOpt commit has an unsupported text layer");
    }
    if(linear!=a->layout->linear_layers ||
       attention!=a->layout->attention_layers)
        return bad(e,"ModelOpt commit State layer counts differ from catalogue");
    if(linear && !c->finish.prefill) {
        lie_cuda_window_shift_serial_args w=shift(a,cfg,0);
        lie_cuda_window_shift_sizes z;
        lie_status s=lie_cuda_window_shift_serial_validate(&w,&z,e);
        if(s!=LIE_OK)return s;
    }
    if(cfg->ple_count) {
        lie_cuda_window_shift_serial_args w=shift(a,cfg,1);
        lie_cuda_window_shift_sizes z;
        lie_status s=lie_cuda_window_shift_serial_validate(&w,&z,e);
        if(s!=LIE_OK)return s;
    }
    return LIE_OK;
}
lie_status lie_cuda_modelopt_serial_commit_enqueue(const lie_cuda_modelopt_commit_args *a,lie_error *e) {
    lie_status s=lie_cuda_modelopt_serial_commit_validate(a,e);if(s!=LIE_OK)return s;
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(a->compute->catalogue);
    if(!a->compute->finish.prefill) {
        uint32_t linear=0;
        for(uint32_t i=0;i<cfg->layers;++i)if(cfg->layer_types[i]==LIE_QWEN_LINEAR) {
            if(a->keep<a->compute->rows) {
                lie_cuda_gdn_args r=replay(a->compute->layer+i,a->keep);
                s=lie_cuda_gdn_serial_enqueue(&r,e);if(s!=LIE_OK)return s;
            }
            a->cur[linear++]^=1u;
        }
        if(linear) {
            lie_cuda_window_shift_serial_args w=shift(a,cfg,0);
            s=lie_cuda_window_shift_serial_enqueue(&w,e);if(s!=LIE_OK)return s;
        }
    }
    if(cfg->ple_count) {
        lie_cuda_window_shift_serial_args w=shift(a,cfg,1);
        s=lie_cuda_window_shift_serial_enqueue(&w,e);if(s!=LIE_OK)return s;
    }
    s=lie_cuda_scalar_u32_enqueue(a->state->pos,*a->position+a->keep,
        a->buffers->stream,e);
    if(s!=LIE_OK)return s;
    if(cfg->ple_count) {
        uint32_t n=a->layout->history_rows;
        for(uint32_t j=0;j<n;++j) {
            int64_t at=(int64_t)a->keep-(int64_t)n+j;
            a->history[j]=at>=0?a->tokens[at]:a->history[n+at];
        }
    }
    *a->position+=a->keep;
    return LIE_OK;
}
