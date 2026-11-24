// SPDX-License-Identifier: MIT
// Complete original numeric/timing fixture; reference selection is frozen at
// build time. Non2048 checks exercise only the unchanged native fallback.
#include "lie/hip_qwen_matrix.h"
#include "hc-down-packed-probe.h"
#include <chrono>
#include <thread>
#if !defined(LIE_HC_PACKED_REFERENCE) || LIE_HC_PACKED_REFERENCE < 0 || LIE_HC_PACKED_REFERENCE > 1
#error "Select exact native or matched packed control"
#endif
static bool hc_packed_control(const lie_qwen_hc_down_chain_bindings *b,void *stream) {
    return b&&b->rows==2048?lie_qualify_hc_down_packed(b,LIE_HC_PACKED_REFERENCE,stream)
                          :lie_hip_qwen_hc_down_silu_half(b,stream);
}
static bool hc_packed_candidate(const lie_qwen_hc_down_chain_bindings *b,void *stream) {
    return lie_qualify_hc_down_packed(b,2,stream);
}
#define lie_hip_qwen_hc_down_silu_half hc_packed_control
#define lie_hip_qwen_hc_down_fixed_surface hc_packed_candidate
#define hc_fixed_graph_check hc_packed_graph_check
#define LIE_HC_DOWN_REUSE_QUALIFICATION 1
#define LIE_HC_DOWN_FIXED_SURFACE_QUALIFICATION 1
#define main hc_packed_fixture_main
#include "hc-down-packed-fixture-body.inc"
#undef main
int main(int argc,char **argv) {
    if(argc==2&&!std::strcmp(argv[1],"--build-info")) {
        std::printf("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"hc-down-packed-wide\",\"private_rows\":2048,\"reference_variant\":%u,\"candidate_variant\":2,\"performance_assessed\":false}\n",LIE_HC_PACKED_REFERENCE);
        return 0;
    }
    return hc_packed_fixture_main(argc,argv);
}
