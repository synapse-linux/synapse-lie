/* SPDX-License-Identifier: MIT */
/* CPU composition contract for the retained Q2 GDN cohort layer route. */
#include "lie/cuda_qwen4exp_recurrent_layer.h"
#include "cuda_qwen4exp_ffn_internal.h"
#include "cuda_qwen4exp_hc_internal.h"
#include <assert.h>
#include <stdint.h>
#include <string.h>

static unsigned cycle_validates,cycle_enqueues,serial_validates,serial_enqueues;
static unsigned readout_enqueues,writeback_enqueues,ffn_enqueues;
static lie_cuda_gdn_cycle *const cycle_owner=(lie_cuda_gdn_cycle *)(uintptr_t)0xABCD;
static lie_pending_rows_ticket const cycle_ticket={(const lie_pending_rows *)(uintptr_t)0xBCDE,7};

lie_status lie_cuda_qwen4exp_hc_readout_validate(
    const lie_cuda_qwen4exp_hc_readout_args *a,
    lie_cuda_qwen4exp_hc_readout_sizes *z,lie_error *e) {
    (void)e;assert(a&&z);memset(z,0,sizeof(*z));
    z->h_bytes=64;z->pss_bytes=16;z->normed_bytes=16;
    z->down_logits_bytes=16;z->inject_logits_bytes=16;
    z->activation_bytes=16;z->up_output_bytes=16;
    z->injection_bytes=16;z->mixed_bytes=64;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_gdn_plan(const lie_cuda_qwen4exp_gdn_args *a,
    lie_cuda_qwen4exp_gdn_sizes *z,lie_error *e) {
    (void)e;assert(a&&z&&a->rows==2u);
    const uint32_t fields[]={LIE_GDN_PROJECTION,LIE_GDN_CONV_WEIGHT,
        LIE_GDN_A_LOG,LIE_GDN_DT_BIAS,LIE_GDN_NORM,LIE_GDN_OUTPUT};
    for(unsigned i=0;i<sizeof(fields)/sizeof(fields[0]);++i)
        assert(!a->gdn.buffers[fields[i]].data&&!a->gdn.buffers[fields[i]].bytes);
    *z=(lie_cuda_qwen4exp_gdn_sizes){.input_bytes=64,.projected_bytes=128,
        .packed_projection_bytes=128,.value_output_bytes=64,.branch_output_bytes=64};
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_gdn_validate(const lie_cuda_qwen4exp_gdn_args *a,
    lie_cuda_qwen4exp_gdn_sizes *z,lie_error *e) {
    (void)a;(void)z;(void)e;++serial_validates;return LIE_BACKEND_FAILED;
}
lie_status lie_cuda_qwen4exp_gdn_enqueue(const lie_cuda_qwen4exp_gdn_args *a,
    lie_error *e) {(void)a;(void)e;++serial_enqueues;return LIE_BACKEND_FAILED;}
lie_status lie_cuda_gdn_validate(const lie_cuda_gdn_args *a,
    lie_cuda_gdn_sizes *z,lie_error *e) {
    (void)a;(void)z;(void)e;return LIE_BACKEND_FAILED;
}

static int has_span(const lie_cuda_qwen4exp_gdn_cycle_args *a,uintptr_t p,uint64_t n) {
    for(uint32_t i=0;i<a->extra_outer_count;++i)
        if(a->extra_outer[i].data==(void *)p&&a->extra_outer[i].bytes==n)return 1;
    return 0;
}
lie_status lie_cuda_qwen4exp_gdn_cycle_validate(lie_cuda_gdn_cycle *owner,
    lie_pending_rows_ticket ticket,uint32_t layer,
    const lie_cuda_qwen4exp_gdn_cycle_args *a,lie_error *e) {
    (void)e;assert(owner==cycle_owner&&ticket.owner==cycle_ticket.owner&&
        ticket.generation==cycle_ticket.generation&&layer==11u);
    assert(a&&a->projection.rows==2u);++cycle_validates;
    /* The cycle already lists this shared scratch as a base operand. */
    assert(!has_span(a,(uintptr_t)a->projection.q8_partials.data,
        a->projection.q8_partials.bytes));
    for(uint32_t i=0;i<a->extra_outer_count;++i)
        if(a->extra_outer[i].data==a->projection.q8_partials.data)
            return LIE_INVALID; /* A nonidentical overlapping extent was retained. */
    if(a->projection.mode!=LIE_CUDA_QMM_DECODE)return LIE_INVALID;
    assert(!a->projection.packed_projection.data&&!a->projection.packed_projection.bytes);
    assert(a->projection.qkv.encoded.data==(void *)(uintptr_t)0xA100);
    assert(a->projection.x.data==(void *)(uintptr_t)0x9000);
    assert(a->output.encoded.data==(void *)(uintptr_t)0xA200);
    assert(a->guard.data==(void *)(uintptr_t)0xA300);
    assert(has_span(a,0x1000,64)&&has_span(a,0x2000,16)&&
        has_span(a,0x15000,16)&&has_span(a,0x18100,4));
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_gdn_cycle_enqueue(lie_cuda_gdn_cycle *owner,
    lie_pending_rows_ticket ticket,uint32_t layer,
    const lie_cuda_qwen4exp_gdn_cycle_args *a,lie_error *e) {
    lie_status s=lie_cuda_qwen4exp_gdn_cycle_validate(owner,ticket,layer,a,e);
    if(s==LIE_OK)++cycle_enqueues;
    return s;
}
lie_status lie_cuda_qwen4exp_hc_branch_validate(
    const lie_cuda_qwen4exp_hc_branch_args *a,
    lie_cuda_qwen4exp_hc_branch_sizes *z,lie_error *e) {
    (void)e;assert(a&&z);memset(z,0,sizeof(*z));z->hout=64;z->inject=16;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_ffn_validate(const lie_cuda_qwen4exp_ffn_args *a,
    lie_cuda_qwen4exp_ffn_sizes *z,lie_error *e) {
    (void)e;assert(a&&z);memset(z,0,sizeof(*z));
    z->readout.normed_bytes=16;z->readout.down_logits_bytes=16;
    z->readout.inject_logits_bytes=16;z->readout.activation_bytes=16;
    z->readout.up_output_bytes=16;z->readout.mixed_bytes=64;
    z->moe.router_logits_bytes=4;z->moe.status_bytes=4;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_hc_branch_norm_validate(
    const lie_cuda_qwen4exp_hc_branch_args *a,
    const lie_cuda_qwen4exp_hc_readout_args *r,lie_error *e) {
    (void)e;assert(a&&r);return LIE_OK;
}
lie_status lie_cuda_qwen4exp_hc_grouped_norm_validate(
    const lie_cuda_qwen4exp_hc_grouped_args *a,
    const lie_cuda_qwen4exp_hc_readout_args *r,lie_error *e) {
    (void)e;assert(a&&r);return LIE_OK;
}
lie_status lie_cuda_qwen4exp_hc_readout_enqueue(
    const lie_cuda_qwen4exp_hc_readout_args *a,lie_error *e) {
    (void)e;assert(a);++readout_enqueues;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_hc_readout_from_norm_enqueue(
    const lie_cuda_qwen4exp_hc_readout_args *a,lie_error *e) {
    return lie_cuda_qwen4exp_hc_readout_enqueue(a,e);
}
lie_status lie_cuda_qwen4exp_hc_branch_norm_enqueue(
    const lie_cuda_qwen4exp_hc_branch_args *a,
    const lie_cuda_qwen4exp_hc_readout_args *r,lie_error *e) {
    (void)e;assert(a&&r);++writeback_enqueues;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_ffn_continue_enqueue(
    const lie_cuda_qwen4exp_ffn_args *a,uint32_t normalized,
    const lie_cuda_qwen4exp_hc_readout_args *next,lie_error *e) {
    (void)e;assert(a&&normalized==1u&&!next);++ffn_enqueues;return LIE_OK;
}

int main(void) {
    lie_cuda_qwen4exp_recurrent_layer_args a={0};
    a.abi_version=LIE_CUDA_QWEN4EXP_RECURRENT_LAYER_ABI;
    a.struct_bytes=sizeof(a);
    static lie_cuda_qwen4exp_gdn_multi_binding binding={
        .abi_version=LIE_CUDA_QWEN4EXP_GDN_MULTI_BINDING_ABI,
        .struct_bytes=sizeof(binding),.cycle_layer=11,.owner=cycle_owner,
        .ticket={.owner=(const lie_pending_rows *)(uintptr_t)0xBCDE,.generation=7},
        .guard={(void *)(uintptr_t)0xA300,4}};
    a.multi_cycle=&binding;
    a.attention_readout=(lie_cuda_qwen4exp_hc_readout_args){
        .mode=LIE_CUDA_QMM_DECODE,.rows=2,.stream=(void *)(uintptr_t)1,
        .h={(void *)(uintptr_t)0x1000,64},.pss={(void *)(uintptr_t)0x2000,16},
        .normed={(void *)(uintptr_t)0x3000,16},.down_logits={(void *)(uintptr_t)0x4000,16},
        .inject_logits={(void *)(uintptr_t)0x5000,16},.activations={(void *)(uintptr_t)0x6000,16},
        .up_output={(void *)(uintptr_t)0x7000,16},.injection={(void *)(uintptr_t)0x8000,16},
        .mixed={(void *)(uintptr_t)0x9000,64},.q8_partials={(void *)(uintptr_t)0xA000,64}};
    a.recurrent=(lie_cuda_qwen4exp_gdn_args){
        .abi_version=LIE_CUDA_QWEN4EXP_GDN_ABI,.struct_bytes=sizeof(a.recurrent),
        .rows=2,.input_stride=2560,.stream=(void *)(uintptr_t)1,
        .qkv={.encoded={(void *)(uintptr_t)0xA100,1}},
        .gate={.encoded={(void *)(uintptr_t)0xA110,1}},
        .beta={.encoded={(void *)(uintptr_t)0xA120,1}},
        .alpha={.encoded={(void *)(uintptr_t)0xA130,1}},
        .convolution={.encoded={(void *)(uintptr_t)0xA140,1}},
        .a_log={.encoded={(void *)(uintptr_t)0xA150,1}},
        .dt_bias={.encoded={(void *)(uintptr_t)0xA160,1}},
        .norm={.encoded={(void *)(uintptr_t)0xA170,1}},
        .output={.encoded={(void *)(uintptr_t)0xA200,1}},
        .x={(void *)(uintptr_t)0x9000,64},.projected={(void *)(uintptr_t)0xB000,128},
        .packed_projection={(void *)(uintptr_t)0xB100,128},
        .value_output={(void *)(uintptr_t)0xB200,64},
        .branch_output={(void *)(uintptr_t)0xB300,64},
        .status={(void *)(uintptr_t)0xB400,4},.q8_partials={(void *)(uintptr_t)0xA000,64},
        .gdn={.mode=LIE_GDN_DECODE,.rows=2,.nk=16,.nv=48,
            .stream=(void *)(uintptr_t)1}};
    binding.weights=(lie_cuda_gdn_cycle_weights){
        .conv_w=a.recurrent.convolution.encoded,
        .a_log=a.recurrent.a_log.encoded,
        .dt_bias=a.recurrent.dt_bias.encoded,
        .norm_w=a.recurrent.norm.encoded,
        .epsilon=a.recurrent.gdn.epsilon};
    a.attention_writeback=(lie_cuda_qwen4exp_hc_branch_args){
        .rows=2,.stream=(void *)(uintptr_t)1,.h={(void *)(uintptr_t)0x1000,64},
        .hout={(void *)(uintptr_t)0x14000,64},.pss={(void *)(uintptr_t)0x2000,16},
        .inject={(void *)(uintptr_t)0x8000,16},.branch={(void *)(uintptr_t)0xB300,64},
        .fault={(void *)(uintptr_t)0xB400,4}};
    a.ffn.readout=(lie_cuda_qwen4exp_hc_readout_args){
        .mode=LIE_CUDA_QMM_DECODE,.rows=2,.stream=(void *)(uintptr_t)1,
        .h={(void *)(uintptr_t)0x14000,64},.pss={(void *)(uintptr_t)0x2000,16},
        .normed={(void *)(uintptr_t)0x15000,16},.down_logits={(void *)(uintptr_t)0x15100,16},
        .inject_logits={(void *)(uintptr_t)0x15200,16},.activations={(void *)(uintptr_t)0x15300,16},
        .up_output={(void *)(uintptr_t)0x15400,16},.mixed={(void *)(uintptr_t)0x15500,64},
        .q8_partials={(void *)(uintptr_t)0xA000,64}};
    a.ffn.moe=(lie_cuda_qwen4exp_moe_args){.status={(void *)(uintptr_t)0x18000,4},
        .router_logits={(void *)(uintptr_t)0x18100,4}};

    a.ffn.moe.q8_partials=a.recurrent.q8_partials;

    lie_cuda_qwen4exp_recurrent_layer_sizes sizes={0};lie_error e={0};
    assert(lie_cuda_qwen4exp_recurrent_layer_validate(&a,&sizes,&e)==LIE_OK);
    assert(cycle_validates==1u&&!serial_validates);
    binding.weights.a_log.data=(void *)(uintptr_t)0xDEAD;
    assert(lie_cuda_qwen4exp_recurrent_layer_validate(&a,&sizes,&e)==LIE_INVALID);
    binding.weights.a_log=a.recurrent.a_log.encoded;
    assert(lie_cuda_qwen4exp_recurrent_layer_validate(&a,&sizes,&e)==LIE_OK);
    assert(lie_cuda_qwen4exp_recurrent_layer_enqueue(&a,&e)==LIE_OK);
    assert(cycle_validates==4u&&cycle_enqueues==1u&&!serial_enqueues);
    assert(readout_enqueues==1u&&writeback_enqueues==1u&&ffn_enqueues==1u);
    a.ffn.moe.q8_partials.bytes/=2u;
    assert(lie_cuda_qwen4exp_recurrent_layer_validate(&a,&sizes,&e)==LIE_INVALID);
    a.ffn.moe.q8_partials=a.recurrent.q8_partials;
    a.recurrent.gdn.mode=LIE_GDN_PREFILL;
    assert(lie_cuda_qwen4exp_recurrent_layer_validate(&a,&sizes,&e)==LIE_INVALID);
    assert(!serial_validates&&cycle_enqueues==1u);
    return 0;
}
