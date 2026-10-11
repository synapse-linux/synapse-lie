/* SPDX-License-Identifier: MIT */
/* TensorFold qwen4_exp/cuda/forward.py::finish, excluding sampling/publication. */
#include "lie/cuda_qwen4exp_head.h"
#include "lie/cuda_qwen4exp_linear.h"
#include <stdint.h>
#include <stdio.h>

enum { HIDDEN=2560u };

static lie_status invalid(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static int multiply(uint64_t a,uint64_t b,uint64_t *out) {
    if(a&&b>UINT64_MAX/a)return 0;
    *out=a*b;return 1;
}
static int overlaps(lie_cuda_span a,uint64_t an,lie_cuda_span b,uint64_t bn) {
    uintptr_t x=(uintptr_t)a.data,y=(uintptr_t)b.data;
    return an&&bn&&(x<y?y-x<an:x-y<bn);
}
static lie_status bind(const lie_cuda_qwen4exp_head_args *a,
    lie_cuda_qwen4exp_hc_readout_args *m,lie_cuda_qwen4exp_tensor_view *output,
    lie_error *e) {
    if(!a||!m||!output||!a->model||!a->weights)
        return invalid(e,"Qwen4Exp final head requires its model and resident weight owner");
    const lie_qwen4exp_global *g=lie_qwen4exp_gguf_global(a->model);
    if(!g)return invalid(e,"Qwen4Exp model catalogue has no global head tensors");
    *m=a->mixer;
    if(m->has_inject)return invalid(e,"Qwen4Exp final HC mixer must omit inject projection");
    lie_status s=lie_cuda_qwen4exp_weights_norm_view(a->weights,&g->hc_head_norm,&m->norm,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_weights_view(a->weights,&g->hc_head_down,&m->down,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_weights_view(a->weights,&g->hc_head_up,&m->up,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_weights_view(a->weights,&g->output,output,e);
    if(s==LIE_OK&&lie_cuda_qwen4exp_hc_readout_fused_eligible(m))
        m->up_output=(lie_cuda_span){0};
    return s;
}

lie_status lie_cuda_qwen4exp_head_validate(const lie_cuda_qwen4exp_head_args *a,
    lie_cuda_qwen4exp_head_sizes *out,lie_error *e) {
    if(!a||!out||a->abi_version!=LIE_CUDA_QWEN4EXP_HEAD_ABI||
       a->struct_bytes!=sizeof(*a)||a->output_f32>1u)
        return invalid(e,"Invalid Qwen4Exp final head ABI or output type");
    lie_cuda_qwen4exp_hc_readout_args mixer;
    lie_cuda_qwen4exp_tensor_view output;
    lie_status s=bind(a,&mixer,&output,e);if(s!=LIE_OK)return s;
    lie_cuda_qwen4exp_head_sizes z={0};
    s=lie_cuda_qwen4exp_hc_readout_validate(&mixer,&z.mixer,e);if(s!=LIE_OK)return s;
    if(!mixer.rows||mixer.rows>65535u/11u)
        return invalid(e,"Qwen4Exp final head row count is outside the model profile");
    s=lie_cuda_qwen4exp_dense_mm_validate(&output,mixer.rows,HIDDEN,mixer.mixed,
        a->logits,a->output_f32,mixer.stream,e);if(s!=LIE_OK)return s;
    uint64_t logit_elements;
    const uint64_t bytes_per_logit=a->output_f32?4u:2u;
    if(output.dimensions[1]>UINT64_MAX/mixer.rows ||
       !multiply(output.dimensions[1],mixer.rows,&logit_elements)||
       !multiply(logit_elements,bytes_per_logit,&z.logits_bytes))
        return invalid(e,"Qwen4Exp vocabulary output extent overflows");
    z.output_weight_bytes=output.encoded.bytes;

    const lie_cuda_span readout[]={mixer.norm.encoded,mixer.down.encoded,mixer.up.encoded,
        mixer.h,mixer.pss,mixer.normed,mixer.down_logits,mixer.inject_logits,
        mixer.activations,mixer.up_output,mixer.mixed,mixer.injection};
    const uint64_t readout_bytes[]={z.mixer.norm_weight_bytes,z.mixer.down_weight_bytes,
        z.mixer.up_weight_bytes,z.mixer.h_bytes,z.mixer.pss_bytes,z.mixer.normed_bytes,
        z.mixer.down_logits_bytes,z.mixer.inject_logits_bytes,z.mixer.activation_bytes,
        z.mixer.up_output_bytes,z.mixer.mixed_bytes,z.mixer.injection_bytes};
    for(unsigned i=0;i<sizeof(readout)/sizeof(readout[0]);++i) {
        if(overlaps(a->logits,z.logits_bytes,readout[i],readout_bytes[i])||
           overlaps(output.encoded,z.output_weight_bytes,readout[i],readout_bytes[i]))
            return invalid(e,"Qwen4Exp final head output or vocabulary weight overlaps HC readout storage");
    }
    *out=z;return LIE_OK;
}

lie_status lie_cuda_qwen4exp_head_enqueue(const lie_cuda_qwen4exp_head_args *a,
    lie_error *e) {
    lie_cuda_qwen4exp_head_sizes sizes;
    lie_status s=lie_cuda_qwen4exp_head_validate(a,&sizes,e);if(s!=LIE_OK)return s;
    lie_cuda_qwen4exp_hc_readout_args mixer;
    lie_cuda_qwen4exp_tensor_view output;
    s=bind(a,&mixer,&output,e);if(s!=LIE_OK)return s;
    s=lie_cuda_qwen4exp_hc_readout_enqueue(&mixer,e);if(s!=LIE_OK)return s;
    (void)sizes;
    return lie_cuda_qwen4exp_dense_mm_enqueue(&output,mixer.rows,HIDDEN,
        mixer.mixed,a->logits,a->output_f32,mixer.stream,e);
}
