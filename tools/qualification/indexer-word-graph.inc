// SPDX-License-Identifier: MIT
// Actual captured graph proof: shared scorer, distinct marks, complete borrowed
// arguments and every serialized dependency. Included after the unchanged Data.
#include "indexer-reuse-graph.h"
static void word_graph(hipGraph_t graph,const std::vector<const Data*>& banks,
                       const std::vector<unsigned>& arms){
 uintptr_t identities[3]{};require(lie_indexer_word_launch_keys(identities),"Unsealed kernel identities");
 const size_t count=banks.size()*arms.size()*2;
 require(count>0&&count<=6,"Bounded graph chains");
 size_t actual=0;check(hipGraphGetNodes(graph,nullptr,&actual));require(actual==count,"Graph node count");
 std::vector<hipGraphNode_t>nodes(actual),ordered(count,nullptr);
 check(hipGraphGetNodes(graph,nodes.data(),&actual));
 for(auto node:nodes){
  hipGraphNodeType type;check(hipGraphNodeGetType(node,&type));
  require(type==hipGraphNodeTypeKernel,"Nonkernel graph node");
  hipKernelNodeParams p{};check(hipGraphKernelNodeGetParams(node,&p));
  require(p.kernelParams&&!p.extra,"Missing typed graph arguments");
  const uint32_t grid[]={p.gridDim.x,p.gridDim.y,p.gridDim.z};
  const uint32_t block[]={p.blockDim.x,p.blockDim.y,p.blockDim.z};
  bool matched=false;
  for(size_t arm_index=0;arm_index<arms.size();++arm_index){
   const unsigned arm=arms[arm_index];require(arm<2,"Graph arm bound");
   for(size_t bank=0;bank<banks.size();++bank)for(unsigned stage=0;stage<2;++stage){
    auto binding=banks[bank]->binding(arm);
    const auto expected=identities[stage?arm+1:0];
    if(reinterpret_cast<uintptr_t>(p.func)!=expected)continue;
    if(!lie_indexer_reuse_graph_node(&binding,4,stage!=0,
       const_cast<const void*const*>(p.kernelParams),stage?8:9,grid,block,p.sharedMemBytes))continue;
    const size_t index=(arm_index*banks.size()+bank)*2+stage;
    require(!matched&&!ordered[index],"Duplicate/ambiguous graph binding");
    matched=true;ordered[index]=node;
   }
  }
  require(matched,"Wrong graph function, operands or geometry");
 }
 for(size_t i=0;i<count;++i){
  require(ordered[i]!=nullptr,"Missing bound graph node");
  size_t n=0;check(hipGraphNodeGetDependencies(ordered[i],nullptr,&n));
  require(n==(i?1u:0u),"Graph dependency count");
  if(i){hipGraphNode_t previous{};check(hipGraphNodeGetDependencies(ordered[i],&previous,&n));
   require(n==1&&previous==ordered[i-1],"Graph dependency order");}
 }
}
static void graph_contract(hipGraph_t graph,const Data& data){
 word_graph(graph,{&data},{0,1});
 std::puts("{\"graph_contract\":true,\"score_blocks\":[129,129],\"distinct_scorers\":1,\"mark_functions\":2,\"nodes\":4,\"bound_arguments\":true,\"linear_dependencies\":true}");
}
static void timing_graph_contract(const hipGraph_t(&graphs)[Arms],
                                  const std::vector<Data>& banks,unsigned depth){
 require(banks.size()==3,"Timing rotating banks");
 std::vector<const Data*> pointers;for(const auto&bank:banks)pointers.push_back(&bank);
 for(unsigned arm=0;arm<Arms;++arm)word_graph(graphs[arm],pointers,{arm});
 std::printf("{\"timing_graph_contract\":true,\"depth\":%u,\"nodes_per_arm\":6,\"score_x\":[128,128],\"score_y\":257,\"threads\":256,\"same_scorer\":true,\"distinct_marks\":2,\"bound_arguments\":true,\"linear_dependencies\":true}\n",depth);
}
