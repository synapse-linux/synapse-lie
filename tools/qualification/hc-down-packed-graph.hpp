// SPDX-License-Identifier: MIT
#include "hc-down-packed-probe.h"
#include "hc-down-packed-graph.h"
#include "hc-down-graph-inspect.hpp"
static bool hc_packed_validate_node(const lie_qwen_hc_down_chain_bindings *b,
    void *const *args,size_t count,const uint32_t grid[3],const uint32_t block[3],
    size_t lds,unsigned arm) {
    return arm<=1 && lie_hcd_packed_graph_node(b,args,count,grid,block,lds,
        arm==0 ? LIE_HC_PACKED_REFERENCE : 2);
}
static void hc_packed_graph_check(hipGraph_t graph,hipStream_t stream,const char *label,
    const std::vector<lie_qwen_hc_down_chain_bindings>&bindings,int timing_arm=-1) {
    const auto parent=lie_qualify_hc_down_packed_kernel(LIE_HC_PACKED_REFERENCE);
    const auto candidate=lie_qualify_hc_down_packed_kernel(2);
    require(parent&&candidate&&parent!=candidate,"Distinct HC packed functions required");
    const char *names[]={hipKernelNameRefByPtr(parent,stream),hipKernelNameRefByPtr(candidate,stream)};
    require(names[0]&&names[1],"HC packed symbol identity missing");
    const HcGraphProtocol protocol={{names[0],names[1]},{4,4},hc_packed_validate_node};
    hc_graph_check(graph,stream,label,bindings,protocol,timing_arm,LIE_HC_GRAPH_FOUR_POINTER_VARIANTS);
}
