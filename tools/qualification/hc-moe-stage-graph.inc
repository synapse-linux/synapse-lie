// SPDX-License-Identifier: MIT
// Retain the original prefix validator; explicitly bind the added argument.
#define lie_qualify_hc_moe_wave_scale_kernel lie_qualify_hc_moe_stages_kernel
#define validate_wave_scale_graph validate_stage_prefix
#include "hc-moe-wave-scale-graph.inc"
#undef validate_wave_scale_graph
#undef lie_qualify_hc_moe_wave_scale_kernel
static void validate_stage_graph(const hipKernelNodeParams& p,
                                 const lie_hmn_binding& b,unsigned v){
 validate_stage_prefix(p,b,v);
 if(v&&graph_arg<uint64_t*>(p,16)!=stage_pointer())
   throw std::runtime_error("Graph stage pointer mismatch");
 std::printf("{\"stage_graph_binding\":%u,\"original_arguments_checked\":16,"
             "\"total_arguments_checked\":%u,\"stamp_pointer_checked\":%s}\n",
             v,v?17:16,v?"true":"false");
}
