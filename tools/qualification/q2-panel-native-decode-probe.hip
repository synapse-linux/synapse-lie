// SPDX-License-Identifier: MIT
// Original ggml Rows4 arithmetic via the pinned Gufo adaptation; see NOTICE.
#include "q2-panel-native-decode-probe.h"
#include "q2-panel-native-load.h"
#include "../../kernels/hip/qwen_flash/moe_dot.hpp"
#ifndef LIE_Q2_PANEL_NATIVE_VARIANT
#error "Select exactly one private control/candidate loader"
#endif
#if LIE_Q2_PANEL_NATIVE_VARIANT == 1
namespace lie::qwen_hip::moe_vector {
#include "q2-panel-native-dot-body.inc"
}
#define vec_dot_q2_K_q8_1 lie_q2_panel_native_dot
#define Q2DownRowsKernel Q2PanelNativeDownRowsKernel
#define LIE_Q2_ENTRY lie_qualify_q2_panel_native_decode
#elif LIE_Q2_PANEL_NATIVE_VARIANT == 0
#define Q2DownRowsKernel Q2PanelRowmajorDownRowsKernel
#define LIE_Q2_ENTRY lie_qualify_q2_panel_rowmajor_decode
#else
#error "Invalid private Q2 loader variant"
#endif
#include "../../kernels/hip/qwen_flash/moe_vector.hpp"
#if LIE_Q2_PANEL_NATIVE_VARIANT == 1
#undef vec_dot_q2_K_q8_1
#endif
extern "C" bool LIE_Q2_ENTRY(const lie_qwen_moe_vector_shape* s,
        const void* weights,size_t bytes,const void* input,const int32_t* ids,
        float* out,void* opaque) {
    lie_qwen_moe_vector_plan p{};
    if(!s||!weights||!input||!ids||!out||bytes!=330301440||
       (reinterpret_cast<uintptr_t>(weights)&3)||
       reinterpret_cast<uintptr_t>(weights)>UINTPTR_MAX-bytes||
       (reinterpret_cast<uintptr_t>(input)&3)||
       (reinterpret_cast<uintptr_t>(ids)&3)||(reinterpret_cast<uintptr_t>(out)&3)||
       s->storage_type!=LIE_GGUF_Q2_K||s->k!=768||s->m!=2560||
       s->tokens!=10||s->used!=1||s->gated||!s->fixed_q2_down||
       !lie_qwen_moe_vector_plan_make(s,&p)||p.count!=1||
       p.steps[0].operation!=LIE_QWEN_MOE_FIXED_Q2_DOWN)return false;
    using namespace lie::qwen_hip::moe_vector;
    const auto& step=p.steps[0];
    hipLaunchKernelGGL((Q2DownRowsKernel<QuantType::Q2_K,4>),
        dim3(step.grid.x,step.grid.y,step.grid.z),dim3(step.block_x,step.block_y),0,
        static_cast<hipStream_t>(opaque),weights,input,ids,out,s->k,s->m,
        p.row_stride,s->input_stride,p.output_stride,p.expert_stride,s->m,
        s->tokens,s->used,nullptr);
    return hipGetLastError()==hipSuccess;
}
#undef Q2DownRowsKernel
#undef LIE_Q2_ENTRY
