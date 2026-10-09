/* SPDX-License-Identifier: MIT */
/* Join ModelOpt native faces to previously owned GDN/attention cache work. */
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
        b->stream==s->stream && rows && rows<=b->layout->options.rows &&
        rows<=s->layout->options.rows && b->layout->options.world==1 &&
        b->layout->options.prefill==s->layout->options.prefill &&
        b->layout->options.abi_version==LIE_CUDA_QWEN_BUFFERS_ABI &&
        s->layout->options.abi_version==LIE_CUDA_MODELOPT_SCRATCH_ABI;
}
static int inside(lie_cuda_span owner,lie_cuda_span part) {
    uintptr_t base=(uintptr_t)owner.data,p=(uintptr_t)part.data;
    return base && p>=base && p-base<=owner.bytes &&
        part.bytes<=owner.bytes-(p-base);
}
lie_status lie_cuda_modelopt_bind_gdn(const lie_cuda_qwen_buffers_view *b,
    const lie_cuda_modelopt_scratch_view *s,
    const lie_cuda_qwen_modelopt_branch_weights *w,uint32_t rows,
    const lie_cuda_gdn_args *core,const lie_cuda_window_shift_serial_args *shift,
    uint32_t *cur,uint32_t cur_index,uint32_t cur_count,
    lie_cuda_modelopt_gdn_args *out,lie_error *e) {
    if(!views(b,s,rows) || !w || !core || !out ||
       w->kind!=LIE_QWEN_LINEAR || core->rows!=rows ||
       core->stream!=b->stream ||
       !inside(b->tensors[LIE_QWB_PROJ],
               core->buffers[LIE_GDN_PROJECTION]) ||
       core->buffers[LIE_GDN_OUTPUT].data!=b->tensors[LIE_QWB_GOUT].data ||
       core->buffers[LIE_GDN_SUMS].data!=b->tensors[LIE_QWB_GXS].data ||
       core->mode!=(b->layout->options.prefill?LIE_GDN_PREFILL:LIE_GDN_DECODE) ||
       (core->mode==LIE_GDN_PREFILL && (!shift || !cur)) ||
       (core->mode==LIE_GDN_DECODE && (shift || cur || cur_index || cur_count)))
        return bad(e,"ModelOpt GDN branch differs from the buffer window");
    lie_cuda_modelopt_gdn_args a={.abi_version=LIE_CUDA_MODELOPT_GDN_ABI,
        .struct_bytes=sizeof(a),.weights=w,.gdn=*core,
        .cur=cur,.cur_index=cur_index,.cur_count=cur_count,
        .cur_expected=cur&&cur_index<cur_count?cur[cur_index]:0};
    if(shift)a.shift=*shift;
    lie_status result=lie_cuda_modelopt_bind_face(b,s,&w->input,rows,
        b->layout->hidden,b->tensors[LIE_QWB_MIXED],
        core->buffers[LIE_GDN_PROJECTION],b->layout->options.prefill,0,&a.input,e);
    if(result!=LIE_OK)return result;
    result=lie_cuda_modelopt_bind_face(b,s,&w->output,rows,
        w->output.columns,core->buffers[LIE_GDN_OUTPUT],
        b->tensors[LIE_QWB_BRANCH],b->layout->options.prefill,0,&a.output,e);
    if(result!=LIE_OK)return result;
    result=lie_cuda_modelopt_gdn_validate(&a,e);
    if(result==LIE_OK)*out=a;
    return result;
}
lie_status lie_cuda_modelopt_bind_attention(const lie_cuda_qwen_buffers_view *b,
    const lie_cuda_modelopt_scratch_view *s,
    const lie_cuda_qwen_modelopt_branch_weights *w,uint32_t rows,
    const lie_cuda_modelopt_attn_args *core,
    lie_cuda_modelopt_attn_args *out,lie_error *e) {
    if(!views(b,s,rows) || !w || !core || !out ||
       w->kind!=LIE_QWEN_ATTENTION || core->prep.rows!=rows ||
       core->prep.stream!=b->stream ||
       core->prep.projected.data!=b->tensors[LIE_QWB_PA].data ||
       core->prep.q.data!=b->tensors[LIE_QWB_Q].data ||
       core->prep.iq.data!=b->tensors[LIE_QWB_IQ].data ||
       core->attention.out.data!=b->tensors[b->layout->options.prefill?
           LIE_QWB_ATTN_O:LIE_QWB_ATTN_OUT].data ||
       core->gate.out.data!=b->tensors[LIE_QWB_GATED].data ||
       core->prefill!=b->layout->options.prefill)
        return bad(e,"ModelOpt attention branch differs from the buffer window");
    lie_cuda_modelopt_attn_args a=*core;
    a.abi_version=LIE_CUDA_MODELOPT_ATTN_ABI;
    a.struct_bytes=sizeof(a);
    a.weights=w;
    lie_status result=lie_cuda_modelopt_bind_face(b,s,&w->input,rows,
        b->layout->hidden,b->tensors[LIE_QWB_MIXED],
        a.prep.projected,b->layout->options.prefill,0,&a.input,e);
    if(result!=LIE_OK)return result;
    result=lie_cuda_modelopt_bind_face(b,s,&w->output,rows,
        w->output.columns,a.gate.out,
        b->tensors[LIE_QWB_BRANCH],b->layout->options.prefill,0,&a.output,e);
    if(result!=LIE_OK)return result;
    result=lie_cuda_modelopt_attn_validate(&a,e);
    if(result==LIE_OK)*out=a;
    return result;
}
