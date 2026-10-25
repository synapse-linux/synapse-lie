// SPDX-License-Identifier: MIT
// Runtime graph enumeration, checked independently by the C17 full-ABI oracle.
#include "hc-down-half-only-graph.h"
#include <algorithm>
#include <string>
static constexpr const char *HcHalfNames[2]={
 "_ZN3lie8qwen_hip7hc_down12_GLOBAL__N_120HcDownSiluHalfKernelILi64ELi32ELi16ELi16ELi256ELi1EEEvPKtS5_PfiiiiiP6__halff",
 "_ZN3lie8qwen_hip7hc_down12_GLOBAL__N_124HcDownSiluHalfOnlyKernelEPKtS4_PfiiiiiP6__halff"};
static void hc_half_graph_check(hipGraph_t graph,hipStream_t stream,const char *label,
 const std::vector<lie_qwen_hc_down_chain_bindings>&bindings,int timing_arm=-1) {
 const unsigned chains=bindings.size();const bool timing=timing_arm>=0;
 require((timing&&chains==3&&timing_arm<2)||(!timing&&chains==2),"Half graph scope");
 size_t count=0;check(hipGraphGetNodes(graph,nullptr,&count));require(count==chains,"Half graph node count");
 std::vector<hipGraphNode_t>nodes(count);check(hipGraphGetNodes(graph,nodes.data(),&count));
 std::vector<unsigned>ids(count);unsigned seen=0;
 for(unsigned bank=0;bank<chains;++bank) {
  const auto& b=bindings[bank];
  std::printf("{\"graph_bank\":\"%s\",\"bank\":%u,\"rows\":%u,\"weights\":%llu,\"input\":%llu,\"activated\":%llu,\"half\":%llu,\"weight_bytes\":%zu,\"input_bytes\":%zu,\"activated_bytes\":%zu,\"half_bytes\":%zu}\n",label,bank,b.rows,
    (unsigned long long)(uintptr_t)b.weights,(unsigned long long)(uintptr_t)b.input,
    (unsigned long long)(uintptr_t)b.activated,(unsigned long long)(uintptr_t)b.half,
    b.weight_bytes,b.input_bytes,b.activated_bytes,b.half_bytes);
 }
 for(size_t i=0;i<count;++i) {
  hipGraphNodeType type{};check(hipGraphNodeGetType(nodes[i],&type));require(type==hipGraphNodeTypeKernel,"Half graph nonkernel");
  hipKernelNodeParams p{};check(hipGraphKernelNodeGetParams(nodes[i],&p));
  const char *name=hipKernelNameRefByPtr(p.func,stream);require(name,"Half graph missing symbol");
  const uint32_t grid[]={p.gridDim.x,p.gridDim.y,p.gridDim.z},block[]={p.blockDim.x,p.blockDim.y,p.blockDim.z};bool found=false;
  for(unsigned bank=0;bank<chains;++bank) {
   unsigned arm=timing?unsigned(timing_arm):bank;
   if(!(seen&(1u<<bank))&&!std::strcmp(name,HcHalfNames[arm])&&lie_hc_half_graph_node(&bindings[bank],p.kernelParams,10,grid,block,p.sharedMemBytes)) {
    found=true;seen|=1u<<bank;ids[i]=bank;
    std::printf("{\"graph_node\":\"%s\",\"bank\":%u,\"arm\":%u,\"symbol\":\"%s\",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"dynamic_lds\":%zu,\"arguments\":[",label,bank,arm,name,grid[0],grid[1],grid[2],block[0],block[1],block[2],size_t(p.sharedMemBytes));
    for(unsigned j=0;j<10;++j) {
     uint64_t value=0;const size_t bytes=(j<3||j==8)?8:4;
     std::memcpy(&value,p.kernelParams[j],bytes);
     std::printf("%s%llu",j?",":"",(unsigned long long)value);
    }
    std::puts("]}");break;
   }
  }
  require(found,"Half graph wrong function/arguments/bank/geometry");
 }
 require(seen==(1u<<chains)-1,"Half graph missing bank");
 size_t ec=0;check(hipGraphGetEdges(graph,nullptr,nullptr,&ec));require(ec==chains-1,"Half graph edge count");
 std::vector<hipGraphNode_t>from(ec),to(ec);check(hipGraphGetEdges(graph,from.data(),to.data(),&ec));unsigned seen_edges=0;
 for(size_t i=0;i<ec;++i) {
  auto f=std::find(nodes.begin(),nodes.end(),from[i]),t=std::find(nodes.begin(),nodes.end(),to[i]);require(f!=nodes.end()&&t!=nodes.end(),"Half graph unknown edge");
  unsigned a=ids[f-nodes.begin()],b=ids[t-nodes.begin()];require(b==a+1&&!(seen_edges&(1u<<a)),"Half graph wrong dependency");seen_edges|=1u<<a;
  std::printf("{\"graph_edge\":\"%s\",\"from\":%u,\"to\":%u}\n",label,a,b);
 }
 require(seen_edges==(1u<<(chains-1))-1,"Half graph missing dependency");
}
