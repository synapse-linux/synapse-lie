// SPDX-License-Identifier: MIT
// Gufo f783fedb Q2 matrix/decode body; lossless global weight panels only.
#include "q2-weight-panel-probe.h"
#include <hip/hip_runtime.h>
#define LIE_QWEN_ROUTED_TEMPLATE_ONLY 1
#define LIE_QWEN_Q2_WEIGHT_PANEL_DIAGNOSTIC 1
#define RoutedQ2HalfStorageKernel RoutedQ2WeightPanelKernel
#include "../../kernels/hip/qwen_flash/routed.hpp"
#undef RoutedQ2HalfStorageKernel
#undef LIE_QWEN_Q2_WEIGHT_PANEL_DIAGNOSTIC
#undef LIE_QWEN_ROUTED_TEMPLATE_ONLY
namespace {
__launch_bounds__(256) __global__ void Q2WeightPanelPackKernel(
    const uint32_t *source,uint32_t *panel) {
    // One CTA per 128 feature rows, all original padding included.
    size_t start=size_t(blockIdx.x)*8064;
    for(unsigned at=threadIdx.x;at<8064;at+=256) {
        size_t index=start+at;
        panel[lie_q2_weight_panel_word(index)]=source[index];
    }
}
}
extern "C" bool lie_qualify_q2_weight_panel_pack(const void *source,size_t source_bytes,
        void *panel,size_t panel_bytes,unsigned experts,void *opaque) {
    if(!lie_q2_weight_panel_pack_valid(source,source_bytes,panel,panel_bytes,experts))return false;
    hipLaunchKernelGGL(Q2WeightPanelPackKernel,dim3(experts*20),dim3(256),0,
        static_cast<hipStream_t>(opaque),static_cast<const uint32_t*>(source),
        static_cast<uint32_t*>(panel));
    return hipGetLastError()==hipSuccess;
}
extern "C" bool lie_qualify_q2_weight_panel(const lie_qwen_routed_request *r,
        const lie_qwen_routed_bindings *b,const void *panel,size_t panel_bytes,void *opaque) {
    lie_qwen_routed_plan p{};
    if(!lie_qwen_routed_q2_down_diagnostic_eligible(r)||
       !lie_qwen_routed_plan_make(r,&p)||!lie_qwen_routed_bindings_valid(r,b)||
       !lie_q2_weight_panel_pack_valid(b->weights,330301440,panel,panel_bytes,512))return false;
    using namespace lie::qwen_hip::routed;
    hipLaunchKernelGGL((RoutedQ2WeightPanelKernel<WeightType::kQ2_K,
        128,48,2,false,false,true,false>),
        dim3(p.grid.x,p.grid.y,p.grid.z),dim3(p.grid.threads),0,
        static_cast<hipStream_t>(opaque),panel,static_cast<const __half*>(b->input),
        b->tiles,b->bounds,b->rows_out,b->rows_out,nullptr,
        reinterpret_cast<float*>(b->output_half),nullptr,r->m,r->k,b->inverse);
    return hipGetLastError()==hipSuccess;
}
