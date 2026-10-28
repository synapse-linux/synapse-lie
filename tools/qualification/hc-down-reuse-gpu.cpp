// SPDX-License-Identifier: MIT
// Keep complete arrays/oracles/timing banks of the retained fixed fixture.
#include "lie/hip_qwen_matrix.h"
#include "hc-down-reuse-probe.h"
#include <chrono>
#include <thread>
static bool hc_reuse_control(const lie_qwen_hc_down_chain_bindings* b,void* stream){
 return b&&b->rows==2048?lie_qualify_hc_down_reuse(b,LIE_HCD_CONTROL,stream)
                      :lie_hip_qwen_hc_down_silu_half(b,stream);
}
static bool hc_reuse_candidate(const lie_qwen_hc_down_chain_bindings* b,void* stream){
 return lie_qualify_hc_down_reuse(b,LIE_HCD_CANDIDATE,stream);
}
#define lie_hip_qwen_hc_down_silu_half hc_reuse_control
#define lie_hip_qwen_hc_down_fixed_surface hc_reuse_candidate
#define hc_fixed_graph_check hc_reuse_graph_check
#define LIE_HC_DOWN_REUSE_QUALIFICATION 1
#define LIE_HC_DOWN_FIXED_SURFACE_QUALIFICATION 1
#define main hc_reuse_fixture_main
#include "hc-down-chain-gpu.cpp"
#undef main
int main(int argc,char**argv){
 if(argc==2&&!std::strcmp(argv[1],"--build-info")){
  std::printf("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\","
   "\"operator\":\"hc-down-reuse\",\"private_rows\":2048,\"control_variant\":%u,"
   "\"candidate_variant\":%u,\"comparison_id\":%u,\"parent_kernels\":1,"
   "\"candidate_kernels\":1,\"performance_assessed\":false}\n",
   unsigned(LIE_HCD_CONTROL),unsigned(LIE_HCD_CANDIDATE),unsigned(LIE_HCD_COMPARISON));
  return 0;
 }
 return hc_reuse_fixture_main(argc,argv);
}
