/* SPDX-License-Identifier: MIT */
/* CPU composition fixture; validates final HC/head binding and submit order only. */
#include "lie/cuda_qwen4exp_head.h"
#include "lie/cuda_qwen4exp_linear.h"
#include <assert.h>
#include <stdint.h>

static lie_qwen4exp_global global;
static int readout_calls,projection_calls;
const lie_qwen4exp_global *lie_qwen4exp_gguf_global(const lie_qwen4exp_gguf *m) {
    return m?&global:NULL;
}
lie_status lie_cuda_qwen4exp_weights_view(const lie_cuda_qwen4exp_weights *w,
    const lie_qwen4exp_tensor *t,lie_cuda_qwen4exp_tensor_view *out,lie_error *e) {
    (void)e;if(!w||!t||!out)return LIE_INVALID;
    if(t==&global.hc_head_norm)*out=(lie_cuda_qwen4exp_tensor_view){
        .encoded={(void *)(uintptr_t)0x10000,20480},.type=LIE_GGUF_BF16,
        .rank=2,.dimensions={2560,4}};
    else if(t==&global.hc_head_down)*out=(lie_cuda_qwen4exp_tensor_view){
        .encoded={(void *)(uintptr_t)0x20000,3481600},.type=LIE_GGUF_Q8_0,
        .rank=2,.dimensions={10240,320}};
    else if(t==&global.hc_head_up)*out=(lie_cuda_qwen4exp_tensor_view){
        .encoded={(void *)(uintptr_t)0x400000,3481600},.type=LIE_GGUF_Q8_0,
        .rank=2,.dimensions={320,10240}};
    else if(t==&global.output)*out=(lie_cuda_qwen4exp_tensor_view){
        .encoded={(void *)(uintptr_t)0x800000,21760},.type=LIE_GGUF_Q8_0,
        .rank=2,.dimensions={2560,8}};
    else return LIE_INVALID;
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_weights_norm_view(const lie_cuda_qwen4exp_weights *w,
    const lie_qwen4exp_tensor *t,lie_cuda_qwen4exp_tensor_view *out,lie_error *e) {
    (void)e;if(!w||!t||!out||t!=&global.hc_head_norm)return LIE_INVALID;
    *out=(lie_cuda_qwen4exp_tensor_view){
        .encoded={(void *)(uintptr_t)0x11000,40960},.type=LIE_GGUF_F32,
        .rank=2,.dimensions={2560,4}};
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_hc_readout_enqueue(
    const lie_cuda_qwen4exp_hc_readout_args *a,lie_error *e) {
    (void)a;(void)e;++readout_calls;return LIE_OK;
}
lie_status lie_cuda_qwen4exp_dense_mm_validate_with_partials_mode(
    const lie_cuda_qwen4exp_tensor_view *w,uint32_t rows,uint32_t stride,
    lie_cuda_span x,lie_cuda_span y,uint32_t output_f32,void *stream,
    lie_cuda_span partials,uint32_t mode,lie_error *e) {
    assert(!partials.data&&!partials.bytes);assert(mode<=LIE_CUDA_QMM_PREFILL);
    (void)e;if(!w||rows!=1||stride!=2560||!x.data||!y.data||output_f32||!stream||
       w->type!=LIE_GGUF_Q8_0||w->dimensions[1]!=8)return LIE_INVALID;
    return LIE_OK;
}
lie_status lie_cuda_qwen4exp_dense_mm_enqueue_with_partials_mode(
    const lie_cuda_qwen4exp_tensor_view *w,uint32_t rows,uint32_t stride,
    lie_cuda_span x,lie_cuda_span y,uint32_t output_f32,void *stream,
    lie_cuda_span partials,uint32_t mode,lie_error *e) {
    lie_status s=lie_cuda_qwen4exp_dense_mm_validate_with_partials_mode(w,rows,stride,x,y,output_f32,stream,partials,mode,e);
    if(s==LIE_OK)++projection_calls;
    return s;
}

static lie_cuda_span span(uintptr_t p,uint64_t n) { return (lie_cuda_span){(void *)p,n}; }
static lie_qwen4exp_tensor dummy(void) { return (lie_qwen4exp_tensor){0}; }
int main(void) {
    global.hc_head_norm=dummy();global.hc_head_down=dummy();
    global.hc_head_up=dummy();global.output=dummy();
    int model,weights;lie_cuda_qwen4exp_head_args a={
        .abi_version=LIE_CUDA_QWEN4EXP_HEAD_ABI,.struct_bytes=sizeof(a),
        .model=(const lie_qwen4exp_gguf *)&model,
        .weights=(const lie_cuda_qwen4exp_weights *)&weights,
        .mixer={.abi_version=LIE_CUDA_QWEN4EXP_HC_READOUT_ABI,
            .struct_bytes=sizeof(a.mixer),.rows=1,.epsilon=1e-6f,
            .stream=(void *)(uintptr_t)0x10,
            .h=span(0x8000000,20480),.pss=span(0x8006000,160),
            .normed=span(0x8100000,20480),.down_logits=span(0x8200000,1280),
            .activations=span(0x8300000,640),
            .up_output=span(0x8400000,20480),
            .mixed=span(0x8500000,5120)},
        .logits=span(0x8600000,16)};
    lie_error error={0};lie_cuda_qwen4exp_head_sizes sizes;
    assert(lie_cuda_qwen4exp_head_validate(&a,&sizes,&error)==LIE_OK);
    assert(sizes.logits_bytes==16&&sizes.output_weight_bytes==21760&&
        sizes.mixer.up_output_bytes==20480);
    assert(lie_cuda_qwen4exp_head_enqueue(&a,&error)==LIE_OK);
    assert(readout_calls==1&&projection_calls==1);
    a.mixer.has_inject=1;
    assert(lie_cuda_qwen4exp_head_validate(&a,&sizes,&error)==LIE_INVALID);
    a.mixer.has_inject=0;a.logits=a.mixer.normed;
    assert(lie_cuda_qwen4exp_head_validate(&a,&sizes,&error)==LIE_INVALID);
    return 0;
}
