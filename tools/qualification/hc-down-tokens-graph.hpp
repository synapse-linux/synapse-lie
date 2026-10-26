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

static void hc_tokens_graph_check(hipGraph_t graph,hipStream_t stream,const char* label,
 const std::vector<lie_qwen_hc_down_chain_bindings>&bindings,int timing_arm=-1) {
 const size_t count=bindings.size();const bool timing=timing_arm>=0;
 require((timing&&count==3&&timing_arm<2)||(!timing&&count==2),"HC tokens graph scope");
 size_t size=0;check(hipGraphGetNodes(graph,nullptr,&size));require(size==count,"HC tokens node count");
 std::vector<hipGraphNode_t>nodes(size);check(hipGraphGetNodes(graph,nodes.data(),&size));
 std::vector<unsigned>ids(size);unsigned seen=0;
 for(unsigned bank=0;bank<count;++bank) {
  const auto&b=bindings[bank];lie_qwen_hc_down_chain_plan plan{};
  require(lie_qwen_hc_down_chain_plan_make(&b,&plan),"Invalid graph binding");
  std::printf("{\"graph_bank\":\"%s\",\"bank\":%u,\"rows\":%u,\"weights\":%llu,\"input\":%llu,\"activated\":%llu,\"half\":%llu,\"weight_bytes\":%zu,\"input_bytes\":%zu,\"activated_bytes\":%zu,\"half_bytes\":%zu}\n",label,bank,b.rows,
   (unsigned long long)(uintptr_t)b.weights,(unsigned long long)(uintptr_t)b.input,
   (unsigned long long)(uintptr_t)b.activated,(unsigned long long)(uintptr_t)b.half,
   b.weight_bytes,b.input_bytes,b.activated_bytes,b.half_bytes);
 }
 for(size_t i=0;i<size;++i) {
  hipGraphNodeType type{};check(hipGraphNodeGetType(nodes[i],&type));require(type==hipGraphNodeTypeKernel,"HC tokens nonkernel node");
  hipKernelNodeParams p{};check(hipGraphKernelNodeGetParams(nodes[i],&p));
  const char*name=hipKernelNameRefByPtr(p.func,stream);require(name&&p.kernelParams,"HC tokens missing ABI");
  require(p.blockDim.x==256&&p.blockDim.y==1&&p.blockDim.z==1&&p.sharedMemBytes==0,"HC tokens block/LDS");
  const uint32_t grid[]={p.gridDim.x,p.gridDim.y,p.gridDim.z};
  const uint32_t block[]={p.blockDim.x,p.blockDim.y,p.blockDim.z};
  bool found=false;
  for(unsigned bank=0;bank<count;++bank) {
   const auto&b=bindings[bank];unsigned arm=timing?unsigned(timing_arm):bank;
   // Short-circuit on function identity before reading its known ten-argument
   // ABI. An unrelated graph node can have fewer parameters.
   if((seen&(1u<<bank))||std::strcmp(name,arm?HcTokensCandidate:HcTokensParent)||
      !lie_hc_down_graph_node(&b,p.kernelParams,10,grid,block,p.sharedMemBytes,arm?64:32))continue;
   found=true;seen|=1u<<bank;ids[i]=bank;
   std::printf("{\"graph_node\":\"%s\",\"bank\":%u,\"arm\":%u,\"symbol\":\"%s\",\"grid\":[%u,%u,%u],\"block\":[256,1,1],\"dynamic_lds\":0,\"arguments\":[",label,bank,arm,name,p.gridDim.x,p.gridDim.y,p.gridDim.z);
   for(unsigned j=0;j<10;++j) {
    uint64_t actual=0;std::memcpy(&actual,p.kernelParams[j],(j<3||j==8)?8:4);
    std::printf("%s%llu",j?",":"",(unsigned long long)actual);
   }
   std::puts("]}");break;
  }
  require(found,"HC tokens wrong function/arguments/bank/tile");
 }
 require(seen==(1u<<count)-1,"HC tokens missing bank");
 size_t ec=0;check(hipGraphGetEdges(graph,nullptr,nullptr,&ec));require(ec==count-1,"HC tokens edge count");
 std::vector<hipGraphNode_t>from(ec),to(ec);check(hipGraphGetEdges(graph,from.data(),to.data(),&ec));unsigned seen_edges=0;
 for(size_t i=0;i<ec;++i) {
  auto f=std::find(nodes.begin(),nodes.end(),from[i]),t=std::find(nodes.begin(),nodes.end(),to[i]);
  require(f!=nodes.end()&&t!=nodes.end(),"HC tokens unknown edge");
  unsigned a=ids[f-nodes.begin()],b=ids[t-nodes.begin()];require(b==a+1&&!(seen_edges&(1u<<a)),"HC tokens wrong dependency");seen_edges|=1u<<a;
  std::printf("{\"graph_edge\":\"%s\",\"from\":%u,\"to\":%u}\n",label,a,b);
 }
 require(seen_edges==(1u<<(count-1))-1,"HC tokens missing dependency");
}
