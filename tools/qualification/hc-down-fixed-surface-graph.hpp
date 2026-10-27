// SPDX-License-Identifier: MIT
#include "hc-down-fixed-surface-graph.h"
#include "hc-down-graph-inspect.hpp"
static void hc_fixed_graph_check(hipGraph_t graph,hipStream_t stream,const char* label,
 const std::vector<lie_qwen_hc_down_chain_bindings>&bindings,int timing_arm=-1) {
 static const HcGraphProtocol protocol={
  {"_ZN3lie8qwen_hip7hc_down12_GLOBAL__N_120HcDownSiluHalfKernelILi64ELi32ELi16ELi16ELi256ELi1EEEvPKtS5_PfiiiiiP6__halff",
   "_ZN3lie8qwen_hip7hc_down12_GLOBAL__N_124HcDownFixedSurfaceKernelEPKtS4_PfP6__half"},
  {10,4},lie_hc_fixed_graph_node};
 hc_graph_check(graph,stream,label,bindings,protocol,timing_arm);
}
