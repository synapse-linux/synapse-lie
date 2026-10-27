// SPDX-License-Identifier: MIT
// One graph observer for HC qualifiers. Numerical entry/ABI policies stay typed.
#include <algorithm>
#include <string>
#include "hc-graph-comparison.h"
struct HcGraphProtocol {
 const char* symbols[2];
 unsigned arguments[2];
 bool (*node_match)(const lie_qwen_hc_down_chain_bindings*,void*const*,size_t,
                    const uint32_t[3],const uint32_t[3],size_t,unsigned);
};

static void hc_graph_check(hipGraph_t graph,hipStream_t stream,const char* label,
 const std::vector<lie_qwen_hc_down_chain_bindings>&bindings,
 const HcGraphProtocol& protocol,int timing_arm=-1,
 lie_hc_graph_comparison comparison=LIE_HC_GRAPH_DISTINCT_VARIANTS) {
 const size_t count=bindings.size();const bool timing=timing_arm>=0;
 require((timing&&count==3&&timing_arm<2)||(!timing&&count==2),"HC graph scope");
 require(lie_hc_graph_comparison_valid(protocol.symbols[0],protocol.symbols[1],
   protocol.arguments[0],protocol.arguments[1],protocol.node_match!=nullptr,
   comparison),"HC graph policy/ABI scope");
 size_t size=0;check(hipGraphGetNodes(graph,nullptr,&size));require(size==count,"HC graph node count");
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
  hipGraphNodeType type{};check(hipGraphNodeGetType(nodes[i],&type));require(type==hipGraphNodeTypeKernel,"HC graph nonkernel node");
  hipKernelNodeParams p{};check(hipGraphKernelNodeGetParams(nodes[i],&p));
  const char*name=hipKernelNameRefByPtr(p.func,stream);require(name&&p.kernelParams,"HC graph missing ABI");
  require(p.blockDim.x==256&&p.blockDim.y==1&&p.blockDim.z==1&&p.sharedMemBytes==0,"HC graph block/LDS");
  const uint32_t grid[]={p.gridDim.x,p.gridDim.y,p.gridDim.z};
  const uint32_t block[]={p.blockDim.x,p.blockDim.y,p.blockDim.z};
  bool found=false;
  for(unsigned bank=0;bank<count;++bank) {
   const auto&b=bindings[bank];unsigned arm=timing?unsigned(timing_arm):bank;
   // Check function identity before reading its known4/10-argument ABI.
   if((seen&(1u<<bank))||std::strcmp(name,protocol.symbols[arm])||
      !protocol.node_match(&b,p.kernelParams,protocol.arguments[arm],grid,block,p.sharedMemBytes,arm))continue;
   found=true;seen|=1u<<bank;ids[i]=bank;
   std::printf("{\"graph_node\":\"%s\",\"bank\":%u,\"arm\":%u,\"symbol\":\"%s\",\"grid\":[%u,%u,%u],\"block\":[256,1,1],\"dynamic_lds\":0,\"arguments\":[",label,bank,arm,name,p.gridDim.x,p.gridDim.y,p.gridDim.z);
   for(unsigned j=0;j<protocol.arguments[arm];++j) {
    uint64_t actual=0;
    const bool pointer=protocol.arguments[arm]==4||j<3||j==8;
    std::memcpy(&actual,p.kernelParams[j],pointer?8:4);
    std::printf("%s%llu",j?",":"",(unsigned long long)actual);
   }
   std::puts("]}");break;
  }
  require(found,"HC graph wrong function/arguments/bank/tile");
 }
 require(seen==(1u<<count)-1,"HC graph missing bank");
 size_t ec=0;check(hipGraphGetEdges(graph,nullptr,nullptr,&ec));require(ec==count-1,"HC graph edge count");
 std::vector<hipGraphNode_t>from(ec),to(ec);check(hipGraphGetEdges(graph,from.data(),to.data(),&ec));unsigned seen_edges=0;
 for(size_t i=0;i<ec;++i) {
  auto f=std::find(nodes.begin(),nodes.end(),from[i]),t=std::find(nodes.begin(),nodes.end(),to[i]);
  require(f!=nodes.end()&&t!=nodes.end(),"HC graph unknown edge");
  unsigned a=ids[f-nodes.begin()],b=ids[t-nodes.begin()];require(b==a+1&&!(seen_edges&(1u<<a)),"HC graph wrong dependency");seen_edges|=1u<<a;
  std::printf("{\"graph_edge\":\"%s\",\"from\":%u,\"to\":%u}\n",label,a,b);
 }
 require(seen_edges==(1u<<(count-1))-1,"HC graph missing dependency");
}
