// SPDX-License-Identifier: MIT
// Actual graph function, argument, tile and dependency observations. The CPU
// reviewer independently checks the emitted complete ABI before using timing.
#include <algorithm>
#include <string>
#include "hc-down-half-only-graph.h"
#if defined(LIE_HC_DOWN_TOKENS_MATCHED) && LIE_HC_DOWN_TOKENS_MATCHED
static constexpr const char* HcTokensReference="matched-BK128";
static constexpr const char* HcTokensParent="_ZN3lie8qwen_hip7hc_down12_GLOBAL__N_120HcDownSiluHalfKernelILi64ELi32ELi16ELi16ELi128ELi1EEEvPKtS5_PfiiiiiP6__halff";
#else
static constexpr const char* HcTokensReference="native-BK256";
static constexpr const char* HcTokensParent="_ZN3lie8qwen_hip7hc_down12_GLOBAL__N_120HcDownSiluHalfKernelILi64ELi32ELi16ELi16ELi256ELi1EEEvPKtS5_PfiiiiiP6__halff";
#endif
static constexpr const char* HcTokensCandidate="_ZN3lie8qwen_hip7hc_down12_GLOBAL__N_120HcDownSiluHalfKernelILi64ELi64ELi16ELi32ELi128ELi1EEEvPKtS5_PfiiiiiP6__halff";

#include "hc-down-graph-inspect.hpp"
static bool hc_tokens_graph_policy(const lie_qwen_hc_down_chain_bindings* b,
 void*const* args,size_t count,const uint32_t grid[3],const uint32_t block[3],
 size_t dynamic_lds,unsigned arm) {
 return arm<2&&lie_hc_down_graph_node(b,args,count,grid,block,dynamic_lds,arm?64:32);
}
static void hc_tokens_graph_check(hipGraph_t graph,hipStream_t stream,const char* label,
 const std::vector<lie_qwen_hc_down_chain_bindings>&bindings,int timing_arm=-1) {
 static const HcGraphProtocol protocol={{HcTokensParent,HcTokensCandidate},
                                       {10,10},hc_tokens_graph_policy};
 hc_graph_check(graph,stream,label,bindings,protocol,timing_arm);
}
