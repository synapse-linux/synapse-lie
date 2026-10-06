/* SPDX-License-Identifier: MIT */
#include "lie/cuda_mtp_input.h"
#include <stdio.h>
static lie_status bad(lie_error *e,const char *m) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",m);
    return LIE_INVALID;
}
static lie_cuda_span flag(lie_cuda_span status,unsigned i) {return (lie_cuda_span){(char *)status.data+i*4,4};}
lie_status lie_cuda_qwen_mtp_input_bind(const lie_cuda_qwen_weights *w,const lie_cuda_qwen_buffers_view *b,uint32_t rows,
    lie_cuda_span status,lie_cuda_span upstream,lie_cuda_mtp_input_args *out,lie_error *e) {
    if(!w || !b || !b->layout || !out || !rows || rows>b->layout->options.rows || !status.data || status.bytes<16 ||
       (uintptr_t)status.data%4 || (uintptr_t)status.data>UINTPTR_MAX-16)
        return bad(e,"Invalid MTP input store, view or status loan");
    const lie_qwen_model_weights *host=lie_cuda_qwen_weights_catalogue(w);
    const lie_qwen_mlx_config *c=lie_qwen_model_weights_config(host);
    const lie_cuda_qwen_global_weights *g=lie_cuda_qwen_weights_global(w);
    const lie_cuda_qwen_mtp_weights *m=lie_cuda_qwen_weights_mtp(w);
    if(!c || !g || !m || b->layout->hidden!=c->hidden || b->layout->streams!=c->hc_streams)
        return bad(e,"MTP input requires pinned resident weights and matching original buffers");
    const uint32_t dims=c->hidden,wide=dims*c->hc_streams;
    const lie_cuda_span *t=b->tensors;
    lie_cuda_mtp_input_args a={.abi_version=1,.struct_bytes=sizeof(a)};
    a.embedding=(lie_cuda_embedding_args){.abi_version=1,.struct_bytes=sizeof(a.embedding),.rows=rows,.vocab=c->vocab,.dims=dims,.copies=1,.stream=b->stream,
        .ids=t[LIE_QWB_IDS],.words=g->embedding.words,.scales=g->embedding.scales,.biases=g->embedding.biases,.output=t[LIE_QWB_MTP_E],.status=flag(status,0),.upstream_status=upstream};
    const lie_cuda_span inputs[]={t[LIE_QWB_MTP_E],t[LIE_QWB_MTP_IN]},outputs[]={t[LIE_QWB_MIXED],t[LIE_QWB_MTP_HN]},sums[]={t[LIE_QWB_XS_MIXED],t[LIE_QWB_MTP_XH]},fc_out[]={t[LIE_QWB_MTP_EO],t[LIE_QWB_MTP_HS]};
    for(unsigned i=0;i<2;++i) {
        a.norm[i]=(lie_cuda_rmsnorm_args){.abi_version=1,.struct_bytes=sizeof(a.norm[i]),.rows=rows,.dims=i?wide:dims,.input_stride=i?wide:dims,.epsilon=(float)c->rms_epsilon,.stream=b->stream,
            .input=inputs[i],.scale=m->norms[i],.output=outputs[i],.sums=sums[i],.status=flag(status,i+1),.upstream_status=flag(status,i)};
        a.fc[i]=(lie_cuda_qmm_args){.abi_version=1,.struct_bytes=sizeof(a.fc[i]),.m=rows*(i?c->hc_streams:1),.n=dims,.k=dims,.input_stride=dims,.mode=b->layout->options.prefill,.stream=b->stream,
            .x=outputs[i],.words=m->fc[i].words,.scales=m->fc[i].scales,.biases=m->fc[i].biases,.sums=sums[i],.output=fc_out[i]};
    }
    a.add=(lie_cuda_stream_add_args){.abi_version=1,.struct_bytes=sizeof(a.add),.rows=rows,.dims=dims,.streams=c->hc_streams,.stream=b->stream,
        .embedding=fc_out[0],.hidden=fc_out[1],.output=t[LIE_QWB_H],.status=flag(status,3),.upstream_status=flag(status,2)};
    lie_status s=lie_cuda_mtp_input_validate(&a,e);if(s==LIE_OK)*out=a;return s;
}
