// SPDX-License-Identifier: MIT
#include "hc-down-reuse-symbols.h"
#include "hc-down-reuse-graph.h"
#include "hc-down-graph-inspect.hpp"
static void hc_reuse_graph_check(hipGraph_t graph,hipStream_t stream,const char* label,
 const std::vector<lie_qwen_hc_down_chain_bindings>&bindings,int timing_arm=-1) {
 static const HcGraphProtocol protocol={{LIE_HCD_CONTROL_SYMBOL,LIE_HCD_CANDIDATE_SYMBOL},
                                       {4,4},lie_hcd_reuse_graph_node};
 hc_graph_check(graph,stream,label,bindings,protocol,timing_arm,
                LIE_HC_GRAPH_FOUR_POINTER_VARIANTS);
}
