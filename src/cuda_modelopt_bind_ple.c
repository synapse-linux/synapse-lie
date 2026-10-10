/* SPDX-License-Identifier: MIT */
/* GPU-only ModelOpt PLE binding; n-gram rows and State tail are caller-owned. */
#include "lie/cuda_modelopt_bind.h"
#include <stdio.h>

static lie_status bad(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static lie_status projection(lie_cuda_qwen_bf16_mm_args *a,uint32_t rows,
    uint32_t n,uint32_t k,void *stream,lie_cuda_span x,
    lie_cuda_span weight,lie_cuda_span output,lie_cuda_span partials,
    lie_error *e) {
    *a=(lie_cuda_qwen_bf16_mm_args){.abi_version=LIE_CUDA_QWEN_BF16_MM_ABI,
        .struct_bytes=sizeof(*a),.m=rows,.n=n,.k=k,.input_stride=k,
        .stream=stream,.x=x,.weights=weight,.output=output,
        .partials=partials};
    lie_cuda_qwen_bf16_mm_sizes z;
    lie_status s=lie_cuda_qwen_bf16_mm_plan(a,&z,e);
    if(s==LIE_OK && !z.partial_bytes)a->partials=(lie_cuda_span){0};
    return s;
}
lie_status lie_cuda_modelopt_bind_ple(const lie_cuda_qwen_buffers_view *b,
    const lie_cuda_modelopt_scratch_view *s,const lie_qwen_mlx_config *cfg,
    const lie_qwen_modelopt_ple_view *host,
    const lie_cuda_qwen_modelopt_ple_weights *w,uint32_t rows,float embedding_scale,
    lie_cuda_span tail,const lie_cuda_span status[4],
    lie_cuda_modelopt_ple_args *out,lie_error *e) {
    if(!b || !b->layout || !b->stream || !s || !s->layout ||
       !cfg || !host || !host->ngram || !w || !status || !out ||
       b->stream!=s->stream || b->layout->options.world!=1 ||
       b->layout->options.prefill!=s->layout->options.prefill ||
       b->layout->options.abi_version!=LIE_CUDA_QWEN_BUFFERS_ABI ||
       s->layout->options.abi_version!=LIE_CUDA_MODELOPT_SCRATCH_ABI ||
       !rows || rows>b->layout->options.rows || rows>s->layout->options.rows ||
       cfg->quant_kind!=LIE_QWEN_QUANT_MODELOPT ||
       cfg->hidden!=b->layout->hidden ||
       cfg->hc_streams!=b->layout->streams)
        return bad(e,"ModelOpt PLE resources differ from the buffer window");
    lie_qwen_ngram_info ni;
    lie_status result=lie_qwen_ngram_get_info(host->ngram,&ni,e);
    if(result!=LIE_OK)return result;
    if((uint64_t)ni.heads*ni.head_dim!=cfg->ple_dim ||
       w->key_rows!=(uint64_t)cfg->hidden*cfg->hc_streams ||
       w->value_rows!=cfg->hidden || w->columns!=cfg->ple_dim)
        return bad(e,"ModelOpt PLE projection rows differ from resident weights");
    const lie_cuda_span *p=b->tensors,*q=s->span;
    lie_cuda_modelopt_ple_args a={.abi_version=LIE_CUDA_MODELOPT_PLE_ABI,
        .struct_bytes=sizeof(a),.inplace=1};
    a.ple=(lie_cuda_ple_args){.abi_version=LIE_CUDA_PLE_ABI,
        .struct_bytes=sizeof(a.ple),.rows=rows,.dims=cfg->hidden,
        .streams=cfg->hc_streams,.heads=ni.heads,.head_dim=ni.head_dim,
        .taps=cfg->ple_kernel,.dilation=cfg->ngram_size,
        .mode=b->layout->options.prefill,
        .table_bits=host->kind==LIE_QWEN_PLE_AFFINE4?4u:16u,
        .epsilon=(float)cfg->rms_epsilon,
        .embedding_scale=embedding_scale,.stream=b->stream};
    lie_cuda_span *v=a.ple.buffers;
    v[LIE_PLE_WORDS]=p[a.ple.table_bits==16?LIE_QWB_PLE_V:LIE_QWB_PLE_W];
    if(a.ple.table_bits==4) {
        v[LIE_PLE_SCALES]=p[LIE_QWB_PLE_S];
        v[LIE_PLE_BIASES]=p[LIE_QWB_PLE_B];
    }
    v[LIE_PLE_X]=p[LIE_QWB_PLE_EMB];
    v[LIE_PLE_XS]=p[LIE_QWB_XS_PLE];
    v[LIE_PLE_KEYS]=p[LIE_QWB_PLE_KEYS];
    v[LIE_PLE_VALUES]=p[LIE_QWB_PLE_VALS];
    v[LIE_PLE_H]=v[LIE_PLE_OUT]=p[LIE_QWB_H];
    v[LIE_PLE_NK]=w->norm_key;
    v[LIE_PLE_NQ]=w->norm_query;
    v[LIE_PLE_NC]=w->norm_conv;
    v[LIE_PLE_CW]=w->conv;
    v[LIE_PLE_TAIL]=tail;
    v[LIE_PLE_GATED]=p[LIE_QWB_PLE_GATED];
    v[LIE_PLE_PSS]=p[LIE_QWB_PLE_PSS];
    v[LIE_PLE_NROW]=p[LIE_QWB_PLE_NROW];
    v[LIE_PLE_UPSTREAM_STATUS]=status[0];
    v[LIE_PLE_EMBED_STATUS]=status[1];
    v[LIE_PLE_GATE_STATUS]=status[2];
    v[LIE_PLE_STATUS]=status[3];
    result=projection(&a.key,rows,w->key_rows,w->columns,b->stream,
        v[LIE_PLE_X],w->key,v[LIE_PLE_KEYS],
        q[LIE_MODELOPT_SCRATCH_FACE_PARTIALS_A],e);
    if(result!=LIE_OK)return result;
    result=projection(&a.value,rows,w->value_rows,w->columns,b->stream,
        v[LIE_PLE_X],w->value,v[LIE_PLE_VALUES],
        q[LIE_MODELOPT_SCRATCH_FACE_PARTIALS_B],e);
    if(result!=LIE_OK)return result;
    lie_cuda_modelopt_ple_sizes z;
    result=lie_cuda_modelopt_ple_validate(&a,&z,e);
    if(result==LIE_OK)*out=a;
    return result;
}
