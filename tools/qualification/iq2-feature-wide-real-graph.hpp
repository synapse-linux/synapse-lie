// SPDX-License-Identifier: MIT
// Actual chain walk and full argument values; independent CPU reader rechecks.
static void real_graph_binding(Device&d,const std::vector<RealBank>&banks,const __half*x) {
 size_t count=0;ck(hipGraphGetNodes(d.graph,nullptr,&count));need(count==192,"Wrong feature graph node count");
 size_t roots=0;ck(hipGraphGetRootNodes(d.graph,nullptr,&roots));need(roots==1,"Feature graph must have one root");
 for(unsigned ordinal=0;ordinal<48;++ordinal){
  const auto&b=banks[ordinal];
  std::printf("{\"graph_bank\":%u,\"weights\":%llu,\"up\":%llu,\"input\":%llu,\"tiles\":%llu,\"bounds\":%llu,\"rows_in\":%llu,\"rows_out\":%llu,\"native_output\":%llu,\"candidate_output\":%llu,\"map_tiles\":%zu,\"pair_offset\":%zu,\"wide_tiles\":%u,\"tail_tiles\":%u,\"padded_rows\":%zu}\n",
   ordinal+1,(unsigned long long)(uintptr_t)(b.gate+G),(unsigned long long)(uintptr_t)(b.up+G),
   (unsigned long long)(uintptr_t)(x+G),(unsigned long long)(uintptr_t)b.tiles,
   (unsigned long long)(uintptr_t)b.bounds,(unsigned long long)(uintptr_t)b.inputs,
   (unsigned long long)(uintptr_t)b.outputs,(unsigned long long)(uintptr_t)(b.result[0]+G),
   (unsigned long long)(uintptr_t)(b.result[1]+G),b.fixture.map_tiles,size_t(b.fixture.route.pair_offset),
   b.fixture.route.pair_tiles,b.fixture.route.tail_tiles,b.fixture.padded_rows);
 }
 hipGraphNode_t current{};ck(hipGraphGetRootNodes(d.graph,&current,&roots));
 for(unsigned i=0;i<192;++i){
  unsigned arm=i/96,ordinal=(i%96)/2;bool wide=(i%2)==0;
  bool candidate=arm!=0 && (wide?128:64)==LIE_IQ2_FEATURE_CANDIDATE_TILE_ROWS;
  hipGraphNodeType type;ck(hipGraphNodeGetType(current,&type));need(type==hipGraphNodeTypeKernel,"Non-kernel feature graph node");
  hipKernelNodeParams node{};ck(hipGraphKernelNodeGetParams(current,&node));
  const char*name=hipKernelNameRefByPtr(node.func,d.stream);
  const char*expected=candidate?LIE_IQ2_FEATURE_CANDIDATE_SYMBOL:wide?LIE_REAL_WIDE_SYMBOL:LIE_IQ2_FEATURE_NATIVE64_SYMBOL;
  auto request=real_request(banks[ordinal],wide);auto b=real_bindings(banks[ordinal],x,arm,wide);
  uint32_t grid[3]={node.gridDim.x,node.gridDim.y,node.gridDim.z};
  uint32_t block[3]={node.blockDim.x,node.blockDim.y,node.blockDim.z};
#if defined(LIE_IQ2_WEIGHT_ADDRESS_QUALIFIER)
  bool binding=lie_iq2_same_shape_graph_node(&request,&b,candidate,
      node.kernelParams,12,grid,block,node.sharedMemBytes);
  need(name && !std::strcmp(name,expected) && binding,
       "Weight-address graph symbol/geometry/arguments differ");
#elif defined(LIE_IQ2_FEATURE_HEADER_REUSE_QUALIFIER)
  bool binding=lie_iq2_same_shape_graph_node(&request,&b,candidate,
      node.kernelParams,12,grid,block,node.sharedMemBytes);
  need(name && !std::strcmp(name,expected) && binding,
       "Header-reuse graph symbol/geometry/arguments differ");
#elif defined(LIE_IQ2_FEATURE_HALF_STAGE_QUALIFIER)
  bool binding=lie_iq2_same_shape_graph_node(&request,&b,candidate,
      node.kernelParams,12,grid,block,node.sharedMemBytes);
  need(name && !std::strcmp(name,expected) && binding,
       "Producer-stage graph symbol/geometry/arguments differ");
#elif defined(LIE_IQ2_FEATURE_WAVE_OUTPUT_QUALIFIER)
  bool binding=lie_iq2_wave_output_graph_node(&request,&b,candidate,
      node.kernelParams,12,grid,block,node.sharedMemBytes);
  need(name && !std::strcmp(name,expected) && binding,
       "Wave-output graph symbol/geometry/arguments differ");
#else
  need(name && !std::strcmp(name,expected) &&
       lie_iq2_feature_graph_node(&request,&b,candidate,node.kernelParams,12,grid,block,node.sharedMemBytes),
       "Feature graph symbol/geometry/arguments differ");
#endif
  std::printf("{\"graph_node\":%u,\"ordinal\":%u,\"arm\":%u,\"tile_rows\":%u,\"candidate\":%s,\"symbol\":\"%s\",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"dynamic_lds\":%zu,\"arguments\":[",
   i,ordinal+1,arm,request.tile_rows,candidate?"true":"false",name,grid[0],grid[1],grid[2],block[0],block[1],block[2],size_t(node.sharedMemBytes));
  for(unsigned j=0;j<12;++j){uintptr_t value;std::memcpy(&value,node.kernelParams[j],sizeof(value));std::printf("%s%llu",j?",":"",(unsigned long long)value);}std::puts("]}");
  size_t next=0;ck(hipGraphNodeGetDependentNodes(current,nullptr,&next));
  need(next==(i==191?0u:1u),"Feature graph dependency count differs");
  if(next){hipGraphNode_t successor{};ck(hipGraphNodeGetDependentNodes(current,&successor,&next));
   std::printf("{\"graph_edge\":%u,\"to\":%u}\n",i,i+1);current=successor;}
 }
#if defined(LIE_IQ2_WEIGHT_ADDRESS_QUALIFIER)
 std::printf("{\"binding\":\"%s\",\"nodes\":192,\"candidate_tile_rows\":128,\"control_features\":128,\"candidate_features\":128,\"native64\":\"%s\",\"native128\":\"%s\",\"candidate\":\"%s\",\"threads\":256,\"explicit_arguments\":2304,\"edges\":191}\n",
  LIE_IQ2_WEIGHT_GRAPH,LIE_IQ2_FEATURE_NATIVE64_SYMBOL,LIE_REAL_WIDE_SYMBOL,LIE_IQ2_FEATURE_CANDIDATE_SYMBOL);
#elif defined(LIE_IQ2_FEATURE_HEADER_REUSE_QUALIFIER)
 std::printf("{\"binding\":\"iq2-feature-header-reuse-real-graph-v1\",\"nodes\":192,\"candidate_tile_rows\":128,\"control_features\":128,\"candidate_features\":128,\"native64\":\"%s\",\"native128\":\"%s\",\"candidate\":\"%s\",\"threads\":256,\"explicit_arguments\":2304,\"edges\":191}\n",
  LIE_IQ2_FEATURE_NATIVE64_SYMBOL,LIE_REAL_WIDE_SYMBOL,LIE_IQ2_FEATURE_CANDIDATE_SYMBOL);
#elif defined(LIE_IQ2_FEATURE_HALF_STAGE_QUALIFIER)
 std::printf("{\"binding\":\"iq2-feature-half-stage-real-graph-v1\",\"nodes\":192,\"candidate_tile_rows\":128,\"control_features\":128,\"candidate_features\":128,\"native64\":\"%s\",\"native128\":\"%s\",\"candidate\":\"%s\",\"threads\":256,\"explicit_arguments\":2304,\"edges\":191}\n",
  LIE_IQ2_FEATURE_NATIVE64_SYMBOL,LIE_REAL_WIDE_SYMBOL,LIE_IQ2_FEATURE_CANDIDATE_SYMBOL);
#elif defined(LIE_IQ2_FEATURE_WAVE_OUTPUT_QUALIFIER)
 std::printf("{\"binding\":\"iq2-feature-wave-output-real-graph-v1\",\"nodes\":192,\"candidate_tile_rows\":128,\"control_features\":128,\"candidate_features\":128,\"native64\":\"%s\",\"native128\":\"%s\",\"candidate\":\"%s\",\"threads\":256,\"explicit_arguments\":2304,\"edges\":191}\n",
  LIE_IQ2_FEATURE_NATIVE64_SYMBOL,LIE_REAL_WIDE_SYMBOL,LIE_IQ2_FEATURE_CANDIDATE_SYMBOL);
#else
 std::printf("{\"binding\":\"iq2-feature-wide-real-graph-v1\",\"nodes\":192,\"candidate_tile_rows\":%u,\"native64\":\"%s\",\"native128\":\"%s\",\"candidate\":\"%s\",\"threads\":256,\"explicit_arguments\":2304,\"edges\":191}\n",
  LIE_IQ2_FEATURE_CANDIDATE_TILE_ROWS,LIE_IQ2_FEATURE_NATIVE64_SYMBOL,LIE_REAL_WIDE_SYMBOL,LIE_IQ2_FEATURE_CANDIDATE_SYMBOL);
#endif
}
