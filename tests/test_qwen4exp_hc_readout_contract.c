/* SPDX-License-Identifier: MIT */
/* CPU-only contract coverage for layer and final-mixer HC readouts. */
#include "lie/cuda_qwen4exp_hc_readout.h"
#include <assert.h>
#include <stdint.h>
#include <string.h>

static lie_cuda_span s(uintptr_t p,uint64_t n) { return (lie_cuda_span){(void *)p,n}; }
static lie_cuda_qwen4exp_tensor_view view(uint32_t type,uint32_t k,uint32_t n,
                                           uintptr_t p,uint64_t bytes) {
    return (lie_cuda_qwen4exp_tensor_view){.encoded={(void *)p,bytes},.type=type,
        .rank=2,.dimensions={k,n}};
}
static lie_cuda_qwen4exp_hc_readout_args base(void) {
    lie_cuda_qwen4exp_hc_readout_args a={
        .abi_version=LIE_CUDA_QWEN4EXP_HC_READOUT_ABI,
        .struct_bytes=sizeof(a),.rows=1,.epsilon=1e-6f,
        .stream=(void *)(uintptr_t)0x10,
        .norm=view(LIE_GGUF_BF16,2560,4,0x10000,20480),
        .down=view(LIE_GGUF_Q8_0,10240,320,0x20000,3481600),
        .up=view(LIE_GGUF_Q8_0,320,10240,0x400000,3481600),
        .h=s(0x800000,20480),.pss=s(0x810000,160),
        .normed=s(0x820000,20480),.down_logits=s(0x830000,1280),
        .activations=s(0x840000,640),.up_output=s(0x850000,20480),
        .mixed=s(0x860000,5120)};
    return a;
}
int main(void) {
    /* A decode-only derivative cannot replace a one-row prefill tail. */
    lie_cuda_qwen4exp_tensor_view native=view(LIE_GGUF_F16,10240,320,0x10000000,6553600);
    native.hc_q8=s(0x20000000,3481600);native.hc_q8_phase_mask=1u;
    lie_cuda_qwen4exp_tensor_view selected=lie_cuda_qwen4exp_hc_weight_phase(native,LIE_CUDA_QMM_PREFILL);
    assert(selected.type==LIE_GGUF_F16&&selected.encoded.data==native.encoded.data);
    selected=lie_cuda_qwen4exp_hc_weight_phase(native,LIE_CUDA_QMM_DECODE);
    assert(selected.type==LIE_GGUF_Q8_0&&selected.encoded.data==native.hc_q8.data);
    assert(!selected.owner&&!selected.source&&!selected.fp8_prefill_budget_bytes);
    assert(native.type==LIE_GGUF_F16&&native.encoded.data!=(void *)native.hc_q8.data);
    lie_error error={0};lie_cuda_qwen4exp_hc_readout_sizes sizes;
    lie_cuda_qwen4exp_hc_readout_args a=base();
    a.down=native;
    assert(lie_cuda_qwen4exp_hc_readout_validate(&a,&sizes,&error)==LIE_OK);
    assert(sizes.down_weight_bytes==3481600);
    a.mode=LIE_CUDA_QMM_PREFILL;
    assert(lie_cuda_qwen4exp_hc_readout_validate(&a,&sizes,&error)==LIE_OK);
    assert(sizes.down_weight_bytes==6553600);
    a.mode=LIE_CUDA_QMM_DECODE;a.down.hc_q8.bytes=1;
    assert(lie_cuda_qwen4exp_hc_readout_validate(&a,&sizes,&error)==LIE_INVALID);
    a=base();
    assert(lie_cuda_qwen4exp_hc_readout_fused_eligible(&a));
    assert(lie_cuda_qwen4exp_hc_readout_validate(&a,&sizes,&error)==LIE_OK);
    assert(!sizes.inject_weight_bytes&&!sizes.inject_logits_bytes&&!sizes.injection_bytes&&
           sizes.up_output_bytes==20480);
    assert(lie_cuda_qwen4exp_hc_readout_q8_upmix_eligible(&a));
    assert(lie_cuda_qwen4exp_hc_readout_upmix_eligible(&a));
    a.up_output=(lie_cuda_span){0};
    assert(lie_cuda_qwen4exp_hc_readout_validate(&a,&sizes,&error)==LIE_OK);
    assert(sizes.up_output_bytes==0u);
    a.up_output=s(0x850000,20479);
    assert(lie_cuda_qwen4exp_hc_readout_validate(&a,&sizes,&error)==LIE_INVALID);
    a.up_output=s(0x850000,0);
    assert(lie_cuda_qwen4exp_hc_readout_validate(&a,&sizes,&error)==LIE_INVALID);
    a.up_output=s(0,20480);
    assert(lie_cuda_qwen4exp_hc_readout_validate(&a,&sizes,&error)==LIE_INVALID);
    a.up_output=a.normed;
    assert(lie_cuda_qwen4exp_hc_readout_validate(&a,&sizes,&error)==LIE_INVALID);
    a.up_output=s(0x850000,20480);
    a.norm.rank=1;a.norm.dimensions[0]=10240;a.norm.dimensions[1]=0;
    assert(lie_cuda_qwen4exp_hc_readout_validate(&a,&sizes,&error)==LIE_OK);
    assert(sizes.norm_weight_bytes==20480);
    a.norm.dimensions[0]=10239;
    assert(lie_cuda_qwen4exp_hc_readout_validate(&a,&sizes,&error)==LIE_INVALID);
    a=base();
    a.injection=s(0x870000,8);
    assert(lie_cuda_qwen4exp_hc_readout_validate(&a,&sizes,&error)==LIE_INVALID);

    a=base();a.h.bytes--;
    assert(lie_cuda_qwen4exp_hc_readout_validate(&a,&sizes,&error)==LIE_INVALID);
    assert(strstr(error.message,"HC h span")&&
        strstr(error.message,"required=20480")&&strstr(error.message,"alignment=16"));

    a=base();a.has_inject=1;
    a.inject_weight=view(LIE_GGUF_F16,10240,4,0x8000000,81920);
    a.inject_logits=s(0x870000,16);a.injection=s(0x880000,8);
    assert(lie_cuda_qwen4exp_hc_readout_fused_eligible(&a));
    assert(lie_cuda_qwen4exp_hc_readout_validate(&a,&sizes,&error)==LIE_OK);
    assert(sizes.inject_weight_bytes==81920&&sizes.inject_logits_bytes==16&&
           sizes.injection_bytes==8);
    a.inject_weight.type=LIE_GGUF_Q2_K;
    assert(lie_cuda_qwen4exp_hc_readout_validate(&a,&sizes,&error)==LIE_INVALID);
    a=base();a.up.type=LIE_GGUF_F16;
    assert(!lie_cuda_qwen4exp_hc_readout_fused_eligible(&a));
    assert(!lie_cuda_qwen4exp_hc_readout_q8_upmix_eligible(&a));
    assert(lie_cuda_qwen4exp_hc_readout_upmix_eligible(&a));
    a.up.encoded.data=(void *)(uintptr_t)0x10000000;
    a.up.encoded.bytes=320u*10240u*2u;
    assert(lie_cuda_qwen4exp_hc_readout_validate(&a,&sizes,&error)==LIE_OK);
    assert(sizes.up_output_bytes==20480u);
    a.up_output=(lie_cuda_span){0};
    assert(lie_cuda_qwen4exp_hc_readout_validate(&a,&sizes,&error)==LIE_OK);
    assert(sizes.up_output_bytes==0u);
    a.up.type=LIE_GGUF_BF16;
    assert(!lie_cuda_qwen4exp_hc_readout_upmix_eligible(&a));
    assert(lie_cuda_qwen4exp_hc_readout_validate(&a,&sizes,&error)==LIE_INVALID);
    a.up_output=s(0x850000,20480u);
    assert(lie_cuda_qwen4exp_hc_readout_validate(&a,&sizes,&error)==LIE_OK);
    a=base();a.rows=17;
    assert(!lie_cuda_qwen4exp_hc_readout_fused_eligible(&a));
    assert(lie_cuda_qwen4exp_hc_readout_q8_upmix_eligible(&a));
    a.up_output=(lie_cuda_span){0};
    assert(lie_cuda_qwen4exp_hc_readout_plan(&a,&sizes,&error)==LIE_OK);
    assert(sizes.up_output_bytes==0u);
    a.abi_version=4u;
    assert(lie_cuda_qwen4exp_hc_readout_plan(&a,&sizes,&error)==LIE_INVALID);
    return 0;
}
