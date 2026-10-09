/* SPDX-License-Identifier: MIT */
/* Shared C17 binding for TensorFold ModelOpt's already-owned GPU arrays. */
#include "lie/cuda_modelopt_bind.h"
#include <stdint.h>
#include <stdio.h>

static lie_status bad(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static int views(const lie_cuda_qwen_buffers_view *b,
                 const lie_cuda_modelopt_scratch_view *s,uint32_t rows) {
    return b && b->layout && b->stream && s && s->layout &&
        s->stream==b->stream &&
        s->layout->options.abi_version==LIE_CUDA_MODELOPT_SCRATCH_ABI &&
        s->layout->options.struct_bytes==sizeof(s->layout->options) &&
        b->layout->options.abi_version==LIE_CUDA_QWEN_BUFFERS_ABI &&
        b->layout->options.struct_bytes==sizeof(b->layout->options) &&
        b->layout->options.world==1 && rows &&
        rows<=b->layout->options.rows && rows<=s->layout->options.rows &&
        b->layout->options.prefill==s->layout->options.prefill;
}
static lie_cuda_span optional(lie_cuda_span span,uint64_t bytes) {
    return bytes?span:(lie_cuda_span){0};
}
lie_status lie_cuda_modelopt_bind_face(const lie_cuda_qwen_buffers_view *b,
    const lie_cuda_modelopt_scratch_view *s,
    const lie_cuda_qwen_modelopt_face_weights *w,uint32_t rows,uint32_t x_stride,
    lie_cuda_span x,lie_cuda_span output,uint32_t prefill,uint32_t bank,
    lie_cuda_modelopt_face_args *out,lie_error *e) {
    if(!views(b,s,rows) || !w || !out || bank>1 || prefill>1 ||
       (prefill!=b->layout->options.prefill &&
        prefill!=b->layout->options.moe_prefill))
        return bad(e,"ModelOpt face resources differ from the buffer window");
    lie_cuda_modelopt_face_args a={.abi_version=LIE_CUDA_MODELOPT_FACE_ABI,.struct_bytes=sizeof(a),
        .m=rows,.x_stride=x_stride,
        .compute_major=s->layout->options.compute_major,
        .prefill=prefill,
        .prefill_fp8=prefill && s->layout->options.prefill_fp8 && !w->force_lane,
        .face=w,.stream=b->stream,
        .x=x,.output=output,
        .fp8_x=s->span[LIE_MODELOPT_SCRATCH_FP8_X],
        .fp8_row_scale=s->span[LIE_MODELOPT_SCRATCH_FP8_ROW_SCALE],
        .temporary=s->span[bank?LIE_MODELOPT_SCRATCH_FACE_TEMPORARY_B:
                              LIE_MODELOPT_SCRATCH_FACE_TEMPORARY_A],
        .partials=s->span[bank?LIE_MODELOPT_SCRATCH_FACE_PARTIALS_B:
                             LIE_MODELOPT_SCRATCH_FACE_PARTIALS_A]};
    lie_cuda_modelopt_face_sizes z;
    lie_status status=lie_cuda_modelopt_face_validate(&a,&z,e);
    if(status==LIE_OK)*out=a;
    return status;
}
lie_status lie_cuda_modelopt_bind_embedding(const lie_cuda_qwen_buffers_view *b,
    const lie_cuda_modelopt_scratch_view *s,
    const lie_cuda_qwen_modelopt_embedding_weights *w,uint32_t rows,
    lie_cuda_modelopt_embedding_args *out,lie_error *e) {
    if(!views(b,s,rows) || !w || !out || w->hidden!=b->layout->hidden)
        return bad(e,"ModelOpt embedding resources differ from the buffer window");
    lie_cuda_modelopt_embedding_args a={.abi_version=1,.struct_bytes=sizeof(a),
        .rows=rows,.vocab=w->vocab,.dims=w->hidden,.copies=b->layout->streams,
        .stream=b->stream,.ids=b->tensors[LIE_QWB_IDS],.table=w->embedding,
        .output=b->tensors[LIE_QWB_H],
        .status=s->span[LIE_MODELOPT_SCRATCH_EMBEDDING_STATUS]};
    lie_cuda_modelopt_embedding_sizes z;
    lie_status status=lie_cuda_modelopt_embedding_validate(&a,&z,e);
    if(status==LIE_OK)*out=a;
    return status;
}
lie_status lie_cuda_modelopt_bind_hc(const lie_cuda_qwen_buffers_view *b,
    const lie_cuda_modelopt_scratch_view *s,const lie_cuda_qwen_modelopt_hc_weights *w,
    uint32_t rows,lie_cuda_modelopt_hc_role role,lie_cuda_span h,
    lie_cuda_span pss,float epsilon,lie_cuda_modelopt_hc_args *out,lie_error *e) {
    if(!views(b,s,rows) || !w || !out || role>LIE_MODELOPT_HC_MIXER ||
       w->wide!=(uint64_t)b->layout->hidden*b->layout->streams ||
       w->low!=b->layout->low ||
       (role==LIE_MODELOPT_HC_MIXER?
           (w->has_inject || w->streams):
           (!w->has_inject || w->streams!=b->layout->streams)))
        return bad(e,"ModelOpt HC resources differ from resident weights");
    const lie_cuda_span *p=b->tensors,*q=s->span;
    lie_cuda_modelopt_hc_args a={.abi_version=1,.struct_bytes=sizeof(a),
        .rows=rows,.dims=b->layout->hidden,.streams=b->layout->streams,
        .low=b->layout->low,.has_inject=w->has_inject,.epsilon=epsilon,
        .stream=b->stream,.h=h,.pss=pss,.scale=w->scale,
        .normed=p[LIE_QWB_NORMED],.norm_sums=p[LIE_QWB_XS_NORMED],
        .down=q[LIE_MODELOPT_SCRATCH_DOWN_F32],
        .act=p[LIE_QWB_ACT],.act_sums=p[LIE_QWB_XS_ACT],
        .inject=w->has_inject?p[role==LIE_MODELOPT_HC_ATTENTION?
            LIE_QWB_INJ_A:LIE_QWB_INJ_M]:(lie_cuda_span){0},
        .up=p[LIE_QWB_UP],.mixed=p[LIE_QWB_MIXED],
        .mix_sums=p[LIE_QWB_XS_MIXED],
        .down_weight=w->down,.up_weight=w->up,
        .down_partials=q[LIE_MODELOPT_SCRATCH_HC_DOWN_PARTIALS],
        .up_partials=q[LIE_MODELOPT_SCRATCH_HC_UP_PARTIALS]};
    lie_cuda_modelopt_hc_sizes z;
    lie_status status=lie_cuda_modelopt_hc_plan(&a,&z,e);
    if(status!=LIE_OK)return status;
    a.down_partials=optional(a.down_partials,z.down.partial_bytes);
    a.up_partials=optional(a.up_partials,z.up.partial_bytes);
    status=lie_cuda_modelopt_hc_validate(&a,&z,e);
    if(status==LIE_OK)*out=a;
    return status;
}
lie_status lie_cuda_modelopt_bind_finish(const lie_cuda_qwen_buffers_view *b,
    const lie_cuda_modelopt_scratch_view *s,const lie_cuda_qwen_modelopt_tail_weights *w,
    uint32_t rows,uint32_t end_count,uint32_t last,uint32_t logits,float epsilon,
    lie_cuda_modelopt_finish_args *out,lie_error *e) {
    if(!views(b,s,rows) || !w || !out || logits>1 ||
       (!b->layout->options.prefill && end_count) ||
       (b->layout->options.prefill &&
           (end_count>rows || end_count>s->layout->options.max_ends ||
            (end_count==1 && last>=rows))))
        return bad(e,"ModelOpt finish rows or prompt ends exceed resources");
    uint32_t selected=b->layout->options.prefill?(end_count?end_count:1):rows;
    if(logits && (selected>b->layout->tensors[LIE_QWB_LOGITS].shape[0] ||
                  w->head.rows>b->layout->options.head_vocab))
        return bad(e,"ModelOpt head output exceeds original logits buffer");
    uint64_t row_bytes=(uint64_t)b->layout->hidden*b->layout->streams*2;
    lie_cuda_span h=b->tensors[LIE_QWB_STREAMS];
    if(b->layout->options.prefill) {
        if(end_count>1)h=s->span[LIE_MODELOPT_SCRATCH_SELECTED_H];
        else {
            uint32_t index=end_count?last:rows-1;
            if(!h.data || (uint64_t)(index+1)*row_bytes>h.bytes)
                return bad(e,"ModelOpt selected stream row exceeds buffer");
            h=(lie_cuda_span){(char*)h.data+(uint64_t)index*row_bytes,row_bytes};
        }
    }
    lie_cuda_modelopt_finish_args a={.abi_version=LIE_CUDA_MODELOPT_FINISH_ABI,
        .struct_bytes=sizeof(a),.rows=rows,
        .prefill=b->layout->options.prefill,.logits=logits,
        .end_count=end_count,.last=last,.weights=w,
        .h=b->tensors[LIE_QWB_H],.streams=b->tensors[LIE_QWB_STREAMS],
        .pss=b->tensors[LIE_QWB_PSS],
        .gather_status=s->span[LIE_MODELOPT_SCRATCH_GATHER_STATUS]};
    if(a.prefill && end_count>1) {
        a.ends=s->span[LIE_MODELOPT_SCRATCH_ENDS_I64];
        a.selected_streams=s->span[LIE_MODELOPT_SCRATCH_SELECTED_H];
        a.selected_pss=s->span[LIE_MODELOPT_SCRATCH_SELECTED_PSS];
    }
    lie_status status=lie_cuda_modelopt_bind_hc(b,s,&w->mixer,selected,
        LIE_MODELOPT_HC_MIXER,h,a.pss,epsilon,&a.mixer,e);
    if(status!=LIE_OK)return status;
    if(logits) {
        status=lie_cuda_modelopt_bind_face(b,s,&w->head,selected,
            b->layout->hidden,b->tensors[LIE_QWB_MIXED],
            b->tensors[LIE_QWB_LOGITS],a.prefill,0,&a.head,e);
        if(status!=LIE_OK)return status;
    }
    *out=a;
    return LIE_OK;
}
lie_status lie_cuda_modelopt_bind_compute(const lie_qwen_modelopt_text_weights *host,
    const lie_cuda_modelopt_text_weights *w,const lie_cuda_qwen_buffers_view *b,
    const lie_cuda_modelopt_scratch_view *s,const lie_cuda_modelopt_layer_args *layers,
    uint32_t rows,uint32_t end_count,uint32_t last,uint32_t logits,float epsilon,
    lie_cuda_modelopt_compute_args *out,lie_error *e) {
    const lie_qwen_mlx_config *cfg=lie_qwen_modelopt_text_weights_config(host);
    if(!cfg || !w || !layers || !out ||
       cfg->quant_kind!=LIE_QWEN_QUANT_MODELOPT || !cfg->layers ||
       !w->submitted || w->failed || w->loaded_layers!=cfg->layers ||
       w->loaded_ple!=cfg->ple_count)
        return bad(e,"ModelOpt compute lacks a complete ordered resident model");
    lie_cuda_modelopt_compute_args a={.abi_version=LIE_CUDA_MODELOPT_COMPUTE_ABI,
        .struct_bytes=sizeof(a),.rows=rows,.catalogue=host,.weights=w,
        .layer=layers,.layer_count=cfg->layers};
    lie_status status=lie_cuda_modelopt_bind_embedding(b,s,&w->embedding,
        rows,&a.embedding,e);
    if(status!=LIE_OK)return status;
    status=lie_cuda_modelopt_bind_finish(b,s,&w->tail,rows,end_count,last,
        logits,epsilon,&a.finish,e);
    if(status==LIE_OK)*out=a;
    return status;
}
