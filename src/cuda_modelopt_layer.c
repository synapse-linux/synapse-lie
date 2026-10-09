/* SPDX-License-Identifier: MIT AND Apache-2.0 */
/* TensorFold qwen4_exp/cuda/forward.py::_pre_moe/layer_forward at
 * 17c73e189f5e6a5304cda7ea37f086f9c49b4788. LICENSE/NOTICE retained.
 * LIE C17 binds existing GPU bodies and owns validation/fault boundaries. */
#include "lie/cuda_modelopt_layer.h"
#include "lie/cuda_hc.h"
#include <stdint.h>
#include <stdio.h>
static lie_status invalid(lie_error *e,const char *message) {
    if(e)snprintf(e->message,sizeof(e->message),"%s",message);
    return LIE_INVALID;
}
static int same(lie_cuda_span a,lie_cuda_span b) {
    return a.data==b.data && a.bytes==b.bytes;
}
static lie_cuda_span fault(lie_cuda_span counts) {
    return (lie_cuda_span){(char*)counts.data+8,4};
}
static lie_cuda_hc_writeback_args writeback(const lie_cuda_modelopt_hc_args *hc,
    const lie_cuda_modelopt_pending *pending) {
    lie_cuda_hc_writeback_args a={.abi_version=LIE_CUDA_HC_ABI,.struct_bytes=sizeof(a),
        .rows=hc->rows,.dims=hc->dims,.streams=hc->streams,
        .stream=hc->stream,.h=hc->h,.hout=hc->h,.pss=hc->pss};
    if(pending) {
        a.mode=2;a.slots=pending->slots;a.y_f32=!pending->prefill;
        a.y=pending->y;a.weights=pending->weights;a.inject=pending->inject;
    }
    return a;
}
static lie_cuda_hc_writeback_args branch_writeback(const lie_cuda_modelopt_layer_args *a,
    lie_cuda_span branch) {
    lie_cuda_hc_writeback_args w={.abi_version=LIE_CUDA_HC_ABI,.struct_bytes=sizeof(w),
        .rows=a->mlp_hc.rows,.dims=a->mlp_hc.dims,.streams=a->mlp_hc.streams,
        .mode=1,.stream=a->mlp_hc.stream,.h=a->mlp_hc.h,
        .hout=a->mlp_hc.h,.pss=a->mlp_hc.pss,
        .branch=branch,.inject=a->attn_hc.inject};
    return w;
}
static const lie_cuda_moe_args *route(const lie_cuda_modelopt_layer_args *a) {
    return a->weights->shared_face?&a->face_moe.route:&a->plain_moe.route;
}
static lie_status prior_check(const lie_cuda_modelopt_layer_args *a,lie_error *e) {
    const lie_cuda_modelopt_pending *p=a->previous;
    if(!p)return LIE_OK;
    if(!p->rows || p->rows!=a->attn_hc.rows || !p->slots ||
       p->prefill>1 || p->stream!=a->attn_hc.stream ||
       !p->y.data || !p->weights.data || !p->inject.data ||
       !p->fault.data || p->fault.bytes<4)
        return invalid(e,"ModelOpt previous MoE writeback is not bound to this segment");
    lie_cuda_hc_writeback_args w=writeback(&a->attn_hc,p);
    return lie_cuda_hc_writeback_guard_validate(&w,p->fault,e);
}
static lie_status pre_moe(const lie_cuda_modelopt_layer_args *a,lie_error *e) {
    if(!a || a->abi_version!=LIE_CUDA_MODELOPT_LAYER_ABI ||
       a->struct_bytes!=sizeof(*a) || !a->weights || a->has_ple>1 ||
       (a->has_ple && !a->ple_weights) || (!a->has_ple && a->ple_weights) ||
       !a->attn_hc.rows || a->attn_hc.rows!=a->mlp_hc.rows ||
       a->attn_hc.dims!=a->mlp_hc.dims ||
       a->attn_hc.streams!=a->mlp_hc.streams ||
       a->attn_hc.epsilon!=a->mlp_hc.epsilon ||
       a->attn_hc.stream!=a->mlp_hc.stream ||
       !same(a->attn_hc.h,a->mlp_hc.h) ||
       !same(a->attn_hc.pss,a->mlp_hc.pss) ||
       !same(a->attn_hc.down_weight,a->weights->hc[0].down) ||
       !same(a->attn_hc.up_weight,a->weights->hc[0].up) ||
       !same(a->attn_hc.scale,a->weights->hc[0].scale) ||
       !same(a->mlp_hc.down_weight,a->weights->hc[1].down) ||
       !same(a->mlp_hc.up_weight,a->weights->hc[1].up) ||
       !same(a->mlp_hc.scale,a->weights->hc[1].scale))
        return invalid(e,"Invalid ModelOpt decoder layer or resident HC binding");
    lie_cuda_modelopt_hc_sizes sizes;
    lie_status s=lie_cuda_modelopt_hc_validate(&a->attn_hc,&sizes,e);if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_hc_validate(&a->mlp_hc,&sizes,e);if(s!=LIE_OK)return s;
    s=prior_check(a,e);if(s!=LIE_OK)return s;
    lie_cuda_hc_writeback_args w=writeback(&a->attn_hc,a->has_ple?NULL:a->previous);
    lie_cuda_hc_writeback_sizes wb;
    s=lie_cuda_hc_writeback_validate(&w,&wb,e);if(s!=LIE_OK)return s;
    if(a->has_ple) {
        const lie_cuda_ple_args *p=&a->ple.ple;
        if(!same(p->buffers[LIE_PLE_H],a->attn_hc.h) ||
           !same(p->buffers[LIE_PLE_OUT],a->attn_hc.h) ||
           p->stream!=a->attn_hc.stream || p->rows!=a->attn_hc.rows ||
           p->dims!=a->attn_hc.dims || p->streams!=a->attn_hc.streams ||
           !same(a->ple.key.weights,a->ple_weights->key) ||
           !same(a->ple.value.weights,a->ple_weights->value) ||
           !same(p->buffers[LIE_PLE_NK],a->ple_weights->norm_key) ||
           !same(p->buffers[LIE_PLE_NQ],a->ple_weights->norm_query) ||
           !same(p->buffers[LIE_PLE_NC],a->ple_weights->norm_conv) ||
           !same(p->buffers[LIE_PLE_CW],a->ple_weights->conv))
            return invalid(e,"ModelOpt PLE differs from staged resident layer");
        lie_cuda_modelopt_ple_sizes ps;
        s=lie_cuda_modelopt_ple_validate(&a->ple,&ps,e);if(s!=LIE_OK)return s;
    }
    lie_cuda_span branch;
    uint32_t prefill;
    if(a->weights->kind==LIE_QWEN_LINEAR) {
        s=lie_cuda_modelopt_gdn_validate(&a->gdn,e);if(s!=LIE_OK)return s;
        if(a->gdn.weights!=&a->weights->branch ||
           !same(a->gdn.input.x,a->attn_hc.mixed) ||
           a->gdn.input.m!=a->attn_hc.rows ||
           a->gdn.input.stream!=a->attn_hc.stream)
            return invalid(e,"ModelOpt GDN is not bound to the attention HC output");
        branch=a->gdn.output.output;
        prefill=a->gdn.gdn.mode==LIE_GDN_PREFILL;
    } else if(a->weights->kind==LIE_QWEN_ATTENTION) {
        s=lie_cuda_modelopt_attn_validate(&a->attn,e);if(s!=LIE_OK)return s;
        if(a->attn.weights!=&a->weights->branch ||
           !same(a->attn.input.x,a->attn_hc.mixed) ||
           a->attn.input.m!=a->attn_hc.rows ||
           a->attn.input.stream!=a->attn_hc.stream)
            return invalid(e,"ModelOpt attention is not bound to the attention HC output");
        branch=a->attn.output.output;
        prefill=a->attn.prefill;
    } else return invalid(e,"Unsupported ModelOpt decoder branch kind");
    if(a->previous && a->previous->prefill!=prefill)
        return invalid(e,"ModelOpt deferred MoE belongs to another execution mode");
    w=branch_writeback(a,branch);
    s=lie_cuda_hc_writeback_validate(&w,&wb,e);if(s!=LIE_OK)return s;
    if(!same(a->attn_hc.inject,w.inject))
        return invalid(e,"ModelOpt branch writeback lacks attention HC inject gates");
    return LIE_OK;
}
lie_status lie_cuda_modelopt_layer_pre_moe_validate(const lie_cuda_modelopt_layer_args *a,lie_error *e) {
    return pre_moe(a,e);
}
lie_status lie_cuda_modelopt_layer_forward_validate(const lie_cuda_modelopt_layer_args *a,lie_error *e) {
    lie_status s=pre_moe(a,e);if(s!=LIE_OK)return s;
    const lie_cuda_moe_args *r=route(a);
    uint32_t prefill=a->weights->kind==LIE_QWEN_LINEAR?
        a->gdn.gdn.mode==LIE_GDN_PREFILL:a->attn.prefill;
    if(!same(r->x,a->mlp_hc.mixed) || r->plan.rows!=a->mlp_hc.rows ||
       r->plan.stream!=a->mlp_hc.stream || r->plan.prefill!=prefill ||
       r->dims!=a->mlp_hc.dims || r->input_stride!=r->dims)
        return invalid(e,"ModelOpt MoE is not bound to the MLP HC output");
    if(a->weights->shared_face) {
        const lie_cuda_qwen_modelopt_face_moe_weights *w=&a->weights->moe.face;
        if(!same(r->router,w->shared.router) ||
           a->face_moe.shared_gate_up.face!=&w->shared.gate_up ||
           a->face_moe.shared_down.face!=&w->shared.down ||
           !same(a->face_moe.routed_gate_up.weights,w->routed.gate_up) ||
           !same(a->face_moe.routed_gate_up.scale,w->routed.up_scale) ||
           !same(a->face_moe.routed_down.weights,w->routed.down) ||
           !same(a->face_moe.routed_down.scale,w->routed.down_scale))
            return invalid(e,"ModelOpt face MoE differs from resident weights");
        return lie_cuda_nvfp4_face_moe_pairs_validate(&a->face_moe,e);
    }
    const lie_cuda_qwen_modelopt_plain_moe_weights *w=&a->weights->moe.plain;
    if(!same(r->router,w->plain.router) ||
       !same(a->plain_moe.shared_gate_up.weight,w->plain.gate_up_bits) ||
       !same(a->plain_moe.shared_gate_up.scale,w->plain.gate_up_scale) ||
       !same(a->plain_moe.shared_gate_up.scale2,w->plain.gate_up_scale2) ||
       !same(a->plain_moe.shared_down.weight,w->plain.down_bits) ||
       !same(a->plain_moe.shared_down.scale,w->plain.down_scale) ||
       !same(a->plain_moe.shared_down.scale2,w->plain.down_scale2) ||
       !same(a->plain_moe.routed_gate_up.weights,w->routed.gate_up) ||
       !same(a->plain_moe.routed_gate_up.scale,w->routed.up_scale) ||
       !same(a->plain_moe.routed_down.weights,w->routed.down) ||
       !same(a->plain_moe.routed_down.scale,w->routed.down_scale))
        return invalid(e,"ModelOpt plain MoE differs from resident weights");
    return lie_cuda_nvfp4_moe_pairs_validate(&a->plain_moe,e);
}
lie_status lie_cuda_modelopt_layer_pre_moe_enqueue(const lie_cuda_modelopt_layer_args *a,lie_error *e) {
    lie_status s=pre_moe(a,e);if(s!=LIE_OK)return s;
    if(a->has_ple && a->previous) {
        lie_cuda_hc_writeback_args w=writeback(&a->attn_hc,a->previous);
        s=lie_cuda_hc_writeback_guard_enqueue(&w,a->previous->fault,e);if(s!=LIE_OK)return s;
    }
    if(a->has_ple) {s=lie_cuda_modelopt_ple_enqueue(&a->ple,e);if(s!=LIE_OK)return s;}
    lie_cuda_hc_writeback_args w=writeback(&a->attn_hc,a->has_ple?NULL:a->previous);
    s=!a->has_ple && a->previous?
        lie_cuda_hc_writeback_guard_enqueue(&w,a->previous->fault,e):
        lie_cuda_hc_writeback_enqueue(&w,e);
    if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_hc_enqueue(&a->attn_hc,e);if(s!=LIE_OK)return s;
    lie_cuda_span branch;
    if(a->weights->kind==LIE_QWEN_LINEAR) {
        s=lie_cuda_modelopt_gdn_enqueue(&a->gdn,e);
        branch=a->gdn.output.output;
    } else {
        s=lie_cuda_modelopt_attn_enqueue(&a->attn,e);
        branch=a->attn.output.output;
    }
    if(s!=LIE_OK)return s;
    w=branch_writeback(a,branch);
    s=lie_cuda_hc_writeback_enqueue(&w,e);if(s!=LIE_OK)return s;
    return lie_cuda_modelopt_hc_enqueue(&a->mlp_hc,e);
}
lie_status lie_cuda_modelopt_layer_forward_enqueue(const lie_cuda_modelopt_layer_args *a,
    lie_cuda_modelopt_pending *out,lie_error *e) {
    if(!out)return invalid(e,"Missing ModelOpt deferred MoE result");
    lie_status s=lie_cuda_modelopt_layer_forward_validate(a,e);if(s!=LIE_OK)return s;
    s=lie_cuda_modelopt_layer_pre_moe_enqueue(a,e);if(s!=LIE_OK)return s;
    s=a->weights->shared_face?lie_cuda_nvfp4_face_moe_pairs_enqueue(&a->face_moe,e):
        lie_cuda_nvfp4_moe_pairs_enqueue(&a->plain_moe,e);
    if(s!=LIE_OK)return s;
    const lie_cuda_moe_args *r=route(a);
    *out=(lie_cuda_modelopt_pending){r->plan.rows,r->plan.slots,r->plan.prefill,
        r->plan.stream,r->pair_output,r->weights,a->mlp_hc.inject,fault(r->plan.counts)};
    return LIE_OK;
}
