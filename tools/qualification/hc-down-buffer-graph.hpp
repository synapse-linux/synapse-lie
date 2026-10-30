// SPDX-License-Identifier: MIT
#include "hc-down-buffer-probe.h"
#include "hc-down-buffer-graph.h"
#include "hc-down-graph-inspect.hpp"
static void hc_buffer_graph_check(hipGraph_t graph,hipStream_t stream,const char *label,
    const std::vector<lie_qwen_hc_down_chain_bindings>&bindings,int timing_arm=-1){
    const auto parent=lie_qualify_hc_down_buffer_kernel(0);
    const auto candidate=lie_qualify_hc_down_buffer_kernel(1);
    require(parent&&candidate&&parent!=candidate,"Distinct HC operand-buffer functions required");
    const char *names[]={hipKernelNameRefByPtr(parent,stream),hipKernelNameRefByPtr(candidate,stream)};
    require(names[0]&&names[1],"HC operand-buffer symbol identity missing");
    const HcGraphProtocol protocol={{names[0],names[1]},{4,4},lie_hcd_buffer_graph_node};
    hc_graph_check(graph,stream,label,bindings,protocol,timing_arm,LIE_HC_GRAPH_FOUR_POINTER_VARIANTS);
}
