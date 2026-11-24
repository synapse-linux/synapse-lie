// SPDX-License-Identifier: MIT
// Complete original-array fixture; no model inference or new timing protocol.
#include "lie/hip_qwen_matrix.h"
#include "hc-down-panel-pair-probe.h"
#include <chrono>
#include <thread>
static bool hc_panel_control(const lie_qwen_hc_down_chain_bindings *b, void *stream) {
    return b && b->rows == 2048
        ? lie_qualify_hc_down_panel_pair(b, LIE_HCD_PANEL_NATIVE, stream)
        : lie_hip_qwen_hc_down_silu_half(b, stream);
}
static bool hc_panel_candidate(const lie_qwen_hc_down_chain_bindings *b, void *stream) {
    return lie_qualify_hc_down_panel_pair(b, LIE_HCD_PANEL_PAIR, stream);
}
#define lie_hip_qwen_hc_down_silu_half hc_panel_control
#define lie_hip_qwen_hc_down_fixed_surface hc_panel_candidate
#define hc_fixed_graph_check hc_panel_graph_check
#define LIE_HC_DOWN_REUSE_QUALIFICATION 1
#define LIE_HC_DOWN_FIXED_SURFACE_QUALIFICATION 1
#define main hc_panel_fixture_main
#include "hc-down-panel-pair-fixture-body.inc"
#undef main
int main(int argc, char **argv) {
    if (argc == 2 && !std::strcmp(argv[1], "--build-info")) {
        std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\","
            "\"operator\":\"hc-down-panel-pair\",\"private_rows\":2048,"
            "\"parent_kernels\":1,\"candidate_kernels\":1,\"performance_assessed\":false}");
        return 0;
    }
    return hc_panel_fixture_main(argc, argv);
}
