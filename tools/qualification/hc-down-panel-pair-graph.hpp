// SPDX-License-Identifier: MIT
#include "hc-down-panel-pair-symbols.h"
#include "hc-down-panel-pair-graph.h"
#include "hc-down-graph-inspect.hpp"
static void hc_panel_graph_check(hipGraph_t graph, hipStream_t stream,
    const char *label, const std::vector<lie_qwen_hc_down_chain_bindings> &bindings,
    int timing_arm = -1) {
    static const HcGraphProtocol protocol = {
        {LIE_HCD_NATIVE_SYMBOL, LIE_HCD_PANEL_PAIR_SYMBOL}, {4, 4},
        lie_hcd_panel_graph_node};
    hc_graph_check(graph, stream, label, bindings, protocol, timing_arm,
                   LIE_HC_GRAPH_FOUR_POINTER_VARIANTS);
}
