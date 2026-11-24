// SPDX-License-Identifier: MIT
// Reuse complete existing arrays, FP64 witnesses, guards, timing and conditioning.
#define lie_qualify_hc_down_buffer lie_qualify_hc_down_unroll4
#define lie_qualify_hc_down_buffer_kernel lie_qualify_hc_down_unroll4_kernel
#include "lie/hip_qwen_matrix.h"
#include "hc-down-unroll4-probe.h"
#include <chrono>
#include <thread>
static bool hc_buffer_control(const lie_qwen_hc_down_chain_bindings *b,void *stream){
    return b&&b->rows==2048?lie_qualify_hc_down_buffer(b,0,stream)
                          :lie_hip_qwen_hc_down_silu_half(b,stream);
}
static bool hc_buffer_candidate(const lie_qwen_hc_down_chain_bindings *b,void *stream){
    return lie_qualify_hc_down_buffer(b,1,stream);
}
#define lie_hip_qwen_hc_down_silu_half hc_buffer_control
#define lie_hip_qwen_hc_down_fixed_surface hc_buffer_candidate
#define hc_fixed_graph_check hc_buffer_graph_check
// Keep the existing balanced idle/three-bank conditioning protocol as well as
// all fixed-surface/tail checks; only its graph observer include is composed.
#define LIE_HC_DOWN_REUSE_QUALIFICATION 1
#define LIE_HC_DOWN_FIXED_SURFACE_QUALIFICATION 1
#define main hc_buffer_fixture_main
#include "hc-down-buffer-fixture-body.inc"
#undef main
int main(int argc,char **argv){
    if(argc==2&&!std::strcmp(argv[1],"--build-info")){
        std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"hc-down-k16-unroll4\",\"private_rows\":2048,\"parent_kernels\":1,\"candidate_kernels\":1,\"performance_assessed\":false}");
        return 0;
    }
    return hc_buffer_fixture_main(argc,argv);
}
