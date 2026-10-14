/* SPDX-License-Identifier: MIT */
/* CPU composition contract for the Q2 QSA MultiDecoder layer route. */
#include "lie/cuda_qwen4exp_attention_layer.h"
#include "cuda_qwen4exp_ffn_internal.h"
#include "cuda_qwen4exp_hc_internal.h"
#include <assert.h>
#include <stdint.h>
#include <string.h>

static unsigned multi_validate_calls,multi_enqueue_calls,single_calls;
static unsigned readout_calls,writeback_calls,ffn_calls;
static lie_cuda_attn_multi_storage_binding storage;

lie_status lie_cuda_qwen4exp_hc_readout_validate(
    const lie_cuda_qwen4exp_hc_readout_args *a,
    lie_cuda_qwen4exp_hc_readout_sizes *z,lie_error *e) {
    (void)e;assert(a&&z);memset(z,0,sizeof(*z));return LIE_OK;
}
lie_status lie_cuda_qwen4exp_attention_multi_storage_validate(
    const lie_cuda_qwen4exp_attention_args *a,
    const lie_cuda_attn_multi_storage_binding *b,
    lie_cuda_qwen4exp_attention_sizes *z,lie_error *e) {
    (void)e;assert(a&&b==&storage&&z);++multi_validate_calls;
    if(a->mode!=LIE_CUDA_QMM_DECODE||a->rows!=2u)return LIE_INVALID;
    memset(z,0,sizeof(*z));return LIE_OK;
}
lie_status lie_cuda_qwen4exp_attention_multi_storage_enqueue(
    const lie_cuda_qwen4exp_attention_args *a,
    const lie_cuda_attn_multi_storage_binding *b,lie_error *e) {
    (void)e;assert(a&&b==&storage&&a->rows==2u);++multi_enqueue_calls;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_attention_validate(
    const lie_cuda_qwen4exp_attention_args *a,
    lie_cuda_qwen4exp_attention_sizes *z,lie_error *e) {
    (void)a;(void)z;(void)e;++single_calls;return LIE_BACKEND_FAILED;
}
lie_status lie_cuda_qwen4exp_attention_enqueue(
    const lie_cuda_qwen4exp_attention_args *a,lie_error *e) {
    (void)a;(void)e;++single_calls;return LIE_BACKEND_FAILED;
}
lie_status lie_cuda_qwen4exp_hc_branch_validate(
    const lie_cuda_qwen4exp_hc_branch_args *a,
    lie_cuda_qwen4exp_hc_branch_sizes *z,lie_error *e) {
    (void)e;assert(a&&z);memset(z,0,sizeof(*z));return LIE_OK;
}
lie_status lie_cuda_qwen4exp_ffn_validate(const lie_cuda_qwen4exp_ffn_args *a,
    lie_cuda_qwen4exp_ffn_sizes *z,lie_error *e) {
    (void)e;assert(a&&z);memset(z,0,sizeof(*z));return LIE_OK;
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
    (void)e;assert(a);++readout_calls;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_hc_readout_from_norm_enqueue(
    const lie_cuda_qwen4exp_hc_readout_args *a,lie_error *e) {
    return lie_cuda_qwen4exp_hc_readout_enqueue(a,e);
}
lie_status lie_cuda_qwen4exp_hc_branch_norm_enqueue(
    const lie_cuda_qwen4exp_hc_branch_args *a,
    const lie_cuda_qwen4exp_hc_readout_args *r,lie_error *e) {
    (void)e;assert(a&&r);++writeback_calls;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_ffn_continue_enqueue(
    const lie_cuda_qwen4exp_ffn_args *a,uint32_t normalized,
    const lie_cuda_qwen4exp_hc_readout_args *next,lie_error *e) {
    (void)e;assert(a&&normalized==1u&&!next);++ffn_calls;return LIE_OK;
}

int main(void) {
    lie_cuda_qwen4exp_attention_layer_args a={0};
    a.abi_version=LIE_CUDA_QWEN4EXP_ATTENTION_LAYER_ABI;
    a.struct_bytes=sizeof(a);a.multi_storage=&storage;
    a.attention_readout=(lie_cuda_qwen4exp_hc_readout_args){
        .mode=LIE_CUDA_QMM_DECODE,.rows=2,.stream=(void *)(uintptr_t)1,
        .h={(void *)(uintptr_t)0x1000,64},.pss={(void *)(uintptr_t)0x2000,16},
        .injection={(void *)(uintptr_t)0x3000,32},
        .mixed={(void *)(uintptr_t)0x4000,64}};
    a.attention=(lie_cuda_qwen4exp_attention_args){
        .mode=LIE_CUDA_QMM_DECODE,.rows=2,.stream=(void *)(uintptr_t)1,
        .x={(void *)(uintptr_t)0x4000,64},
        .branch_output={(void *)(uintptr_t)0x5000,64},
        .gate={.status={(void *)(uintptr_t)0x6000,4}}};
    a.attention_writeback=(lie_cuda_qwen4exp_hc_branch_args){
        .rows=2,.stream=(void *)(uintptr_t)1,
        .h={(void *)(uintptr_t)0x1000,64},.hout={(void *)(uintptr_t)0x7000,64},
        .pss={(void *)(uintptr_t)0x2000,16},.inject={(void *)(uintptr_t)0x3000,32},
        .branch={(void *)(uintptr_t)0x5000,64},.fault={(void *)(uintptr_t)0x6000,4}};
    a.ffn.readout=(lie_cuda_qwen4exp_hc_readout_args){
        .mode=LIE_CUDA_QMM_DECODE,.rows=2,.stream=(void *)(uintptr_t)1,
        .h={(void *)(uintptr_t)0x7000,64},.pss={(void *)(uintptr_t)0x2000,16}};
    a.ffn.moe.status=(lie_cuda_span){(void *)(uintptr_t)0x8000,4};

    lie_error e={0};lie_cuda_qwen4exp_attention_layer_sizes sizes={0};
    assert(lie_cuda_qwen4exp_attention_layer_validate(&a,&sizes,&e)==LIE_OK);
    assert(multi_validate_calls==1u&&single_calls==0u);
    assert(lie_cuda_qwen4exp_attention_layer_enqueue(&a,&e)==LIE_OK);
    assert(multi_validate_calls==2u&&multi_enqueue_calls==1u&&single_calls==0u);
    assert(readout_calls==1u&&writeback_calls==1u&&ffn_calls==1u);

    a.attention.mode=LIE_CUDA_QMM_PREFILL;
    assert(lie_cuda_qwen4exp_attention_layer_validate(&a,&sizes,&e)==LIE_INVALID);
    assert(multi_enqueue_calls==1u&&readout_calls==1u&&writeback_calls==1u&&ffn_calls==1u);
    return 0;
}
