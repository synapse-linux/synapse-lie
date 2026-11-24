// SPDX-License-Identifier: MIT
// Synthetic exact-provider Q2_K operand qualification; no model throughput.
#include "q2-probe-common.hpp"
#include "q2-full-array-proof.hpp"
#if defined(LIE_Q2_CANDIDATE_WEIGHT_PANEL)
#include "q2-weight-panel-probe.h"
constexpr auto kCandidate = LIE_QWEN_ROUTED_Q2_SCALED_HALF;
constexpr auto kOperatorName = "q2-weight-panel";
#elif (defined(LIE_Q2_CANDIDATE_COMPACT_CODE_STAGE) || defined(LIE_Q2_CANDIDATE_WEIGHT_PANEL))
#include "q2-compact-code-stage-probe.h"
constexpr auto kCandidate = LIE_QWEN_ROUTED_Q2_SCALED_HALF;
constexpr auto kOperatorName = "q2-compact-code-stage";
#elif defined(LIE_Q2_CANDIDATE_FIXED_SURFACE)
#include "q2-fixed-surface-probe.h"
constexpr auto kCandidate = LIE_QWEN_ROUTED_Q2_SCALED_HALF;
constexpr auto kOperatorName = "q2-fixed-surface";
#elif defined(LIE_Q2_CANDIDATE_PALETTE_STAGE)
#include "q2-palette-stage-probe.h"
constexpr auto kCandidate = LIE_QWEN_ROUTED_Q2_SCALED_HALF;
constexpr auto kOperatorName = "q2-palette-stage";
#elif defined(LIE_Q2_CANDIDATE_CODE_REUSE)
constexpr auto kCandidate = LIE_QWEN_ROUTED_Q2_SCALED_HALF;
constexpr auto kOperatorName = "q2-code-reuse";
#elif defined(LIE_Q2_CANDIDATE_LIVE_ACT)
constexpr auto kCandidate = LIE_QWEN_ROUTED_Q2_SCALED_HALF;
constexpr auto kOperatorName = "q2-live-act";
#elif defined(LIE_Q2_CANDIDATE_HALF_FRAGMENT)
constexpr auto kCandidate = LIE_QWEN_ROUTED_Q2_SCALED_HALF;
constexpr auto kOperatorName = "q2-half-fragment";
#elif defined(LIE_Q2_CANDIDATE_PAIR_LOAD)
constexpr auto kCandidate = LIE_QWEN_ROUTED_Q2_SCALED_HALF;
constexpr auto kOperatorName = "q2-pair-load";
#elif defined(LIE_Q2_CANDIDATE_BANKS)
constexpr auto kCandidate = LIE_QWEN_ROUTED_Q2_SCALED_HALF_BANKS;
constexpr auto kOperatorName = "q2-wmma-banks";
#else
constexpr auto kCandidate = LIE_QWEN_ROUTED_Q2_SCALED_HALF_WAVE;
constexpr auto kOperatorName = "q2-wave-stage";
#endif
#ifdef LIE_Q2_TIMING_CONDITIONED
constexpr unsigned kConditioningCalls = 2;
constexpr auto kTimingRoute = "eager_stream_sync_wall_conditioned2";
#else
constexpr unsigned kConditioningCalls = 0;
constexpr auto kTimingRoute = "eager_stream_sync_wall";
#endif
#ifdef LIE_Q2_TIMING_LONG
constexpr unsigned kTimingRepeats = 64;
#else
constexpr unsigned kTimingRepeats = 8;
#endif
#if defined(LIE_Q2_CANDIDATE_WEIGHT_PANEL)
#include "q2-weight-panel-fixture.hpp"
#endif
static bool route(bool candidate, const lie_qwen_routed_request* request,
                  const lie_qwen_routed_bindings* bindings, void* stream) {
#if defined(LIE_Q2_CANDIDATE_WEIGHT_PANEL)
 if(candidate){if(q2_panel_fixture::capture_pack)q2_panel_fixture::pack(static_cast<hipStream_t>(stream));return lie_qualify_q2_weight_panel(request,bindings,q2_panel_fixture::mirror,q2_panel_fixture::Payload,stream);}
#elif (defined(LIE_Q2_CANDIDATE_COMPACT_CODE_STAGE) || defined(LIE_Q2_CANDIDATE_WEIGHT_PANEL))
 if(candidate)return lie_qualify_q2_compact_code_stage(request,bindings,stream);
#elif defined(LIE_Q2_CANDIDATE_FIXED_SURFACE)
 if(candidate)return lie_qualify_q2_fixed_surface(request,bindings,stream);
#elif defined(LIE_Q2_CANDIDATE_PALETTE_STAGE)
 if(candidate)return lie_qualify_q2_palette_stage(request,bindings,stream);
#elif defined(LIE_Q2_CANDIDATE_CODE_REUSE)
 if(candidate)return lie_hip_qwen_routed_code_reuse(request,bindings,stream);
#elif defined(LIE_Q2_CANDIDATE_LIVE_ACT)
 if(candidate)return lie_hip_qwen_routed_live_act(request,bindings,stream);
#elif defined(LIE_Q2_CANDIDATE_PAIR_LOAD)
 if(candidate)return lie_hip_qwen_routed_pair_load(request,bindings,stream);
#elif defined(LIE_Q2_CANDIDATE_HALF_FRAGMENT)
 if(candidate)return lie_hip_qwen_routed_half_fragment(request,bindings,stream);
#else
 (void)candidate;
#endif
 return lie_hip_qwen_routed(request,bindings,stream);
}
int main(int argc,char**argv){
 if(argc==2&&!std::strcmp(argv[1],"--build-info")){std::printf("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"%s\",\"timing_conditioning_calls\":%u,\"timing_repeats\":%u,\"performance_assessed\":false}\n",kOperatorName,kConditioningCalls,kTimingRepeats);return 0;}
 if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
 int fd=open(argv[2],O_CREAT|O_EXCL|O_WRONLY,0600);if(fd<0)return 2;gzFile out=gzdopen(fd,"wb1");if(!out){close(fd);return 2;}
 std::ofstream witness(std::string(argv[2])+".witness.jsonl");
 Device weights;bool passed=false;unsigned cases=0,graphs=0,refusals=0,timings=0;bool all_closed=true;
 try{
  hipDeviceProp_t prop{};ck(hipGetDeviceProperties(&prop,0));need(!std::strncmp(prop.gcnArchName,"gfx1151",7)&&prop.warpSize==32,"Unexpected GPU");
  uint32_t seed=0x936512ab;std::vector<unsigned char>hw(size_t(Experts)*M*RowBytes+2*G,0x5a);
  for(size_t row=0;row<size_t(Experts)*M;++row)for(unsigned sb=0;sb<3;++sb){auto*b=hw.data()+G+row*RowBytes+sb*84;
   for(unsigned j=0;j<80;++j)b[j]=static_cast<unsigned char>(word(seed));
   uint16_t d=half_bits((row%11==0?0.0f:(row&1?-1.0f:1.0f))*float(row%31+1)*0.000317f),mn=half_bits(float((row+sb)%23+1)*0.000193f);
   std::memcpy(b+80,&d,2);std::memcpy(b+82,&mn,2);
  }
  auto*dw=weights.take<unsigned char>(hw.size());put(dw,hw);
#if defined(LIE_Q2_CANDIDATE_WEIGHT_PANEL)
  q2_panel_fixture::setup(weights,dw,hw);
#endif
  std::vector<std::vector<unsigned>>patterns={{0,1},{15,16,17},{31,32,33},{47,48,49},{63,64,65},{95,96,97},{1,129,3,64,0}};
  patterns.push_back(std::vector<unsigned>(Experts,40));std::vector<unsigned>skew(Experts);const unsigned bands[]={0,1,15,17,33,49,97};for(unsigned e=0;e<Experts;++e)skew[e]=bands[e%7];patterns.push_back(skew);
  patterns.push_back({1,17,49}); patterns.push_back({1,17,49});
#if defined(LIE_Q2_CANDIDATE_LIVE_ACT) || defined(LIE_Q2_CANDIDATE_HALF_FRAGMENT) || defined(LIE_Q2_CANDIDATE_CODE_REUSE) || defined(LIE_Q2_CANDIDATE_PALETTE_STAGE) || defined(LIE_Q2_CANDIDATE_FIXED_SURFACE) || (defined(LIE_Q2_CANDIDATE_COMPACT_CODE_STAGE) || defined(LIE_Q2_CANDIDATE_WEIGHT_PANEL))
  // Also exercise non-padded descriptors: the last live16fragment must
  // receive explicit zeros even for rows beyond the actual bucket bound.
  patterns.push_back({1,17,33});patterns.push_back({47,49});patterns.push_back({15,31});
#endif
  for(unsigned index=0;index<patterns.size();++index){
   const auto&counts=patterns[index];unsigned slots=std::accumulate(counts.begin(),counts.end(),0u);
   std::vector<int32_t>bounds(counts.size()+1),tiles,map,slot_expert(slots);unsigned cursor=0;
   for(unsigned e=0;e<counts.size();++e){unsigned padded=(counts[e]+15)/16*16;
#if defined(LIE_Q2_CANDIDATE_LIVE_ACT) || defined(LIE_Q2_CANDIDATE_HALF_FRAGMENT) || defined(LIE_Q2_CANDIDATE_CODE_REUSE) || defined(LIE_Q2_CANDIDATE_PALETTE_STAGE) || defined(LIE_Q2_CANDIDATE_FIXED_SURFACE) || (defined(LIE_Q2_CANDIDATE_COMPACT_CODE_STAGE) || defined(LIE_Q2_CANDIDATE_WEIGHT_PANEL))
    if(index>=11)padded=counts[e];
#endif
    bounds[e+1]=bounds[e]+padded;
    for(unsigned t=0;t<padded;t+=48)tiles.push_back(int32_t(e|(t/48)<<16));
    for(unsigned t=0;t<padded;++t){int32_t slot=t<counts[e]?int32_t(slots-1-cursor++):-1;map.push_back(slot);if(slot>=0)slot_expert[slot]=e;}
   }
   need(cursor==slots&&!tiles.empty(),"Invalid fixture map");
#if defined(LIE_Q2_CANDIDATE_LIVE_ACT) || defined(LIE_Q2_CANDIDATE_HALF_FRAGMENT) || defined(LIE_Q2_CANDIDATE_CODE_REUSE) || defined(LIE_Q2_CANDIDATE_PALETTE_STAGE) || defined(LIE_Q2_CANDIDATE_FIXED_SURFACE) || (defined(LIE_Q2_CANDIDATE_COMPACT_CODE_STAGE) || defined(LIE_Q2_CANDIDATE_WEIGHT_PANEL))
   if(index>=11){
    std::printf("{\"descriptors\":true,\"pattern\":%u,\"first_case\":%u,\"counts\":[",index,cases);
    for(size_t j=0;j<counts.size();++j)std::printf("%s%u",j?",":"",counts[j]);
    std::printf("],\"bounds\":[");
    for(size_t j=0;j<bounds.size();++j)std::printf("%s%d",j?",":"",bounds[j]);
    std::printf("],\"tiles\":[");
    for(size_t j=0;j<tiles.size();++j)std::printf("%s%d",j?",":"",tiles[j]);
    std::printf("]}\n");
   }
#endif
   Device d;ck(hipStreamCreate(&d.stream));bool closed=false,retirement_attempted=false;
   try{
    const unsigned offset=G+(index==patterns.size()-2?1:0);
    const size_t count=size_t(slots+13)*M+2*G+1;
    std::vector<uint16_t>hx(size_t(slots)*K);for(auto&v:hx)v=half_bits(index+1==patterns.size()?0.0f:(int(word(seed)%257)-128)/64.0f);
    std::vector<float>inv(slots);for(unsigned s=0;s<slots;++s)inv[s]=(s%7==0?-1.0f:1.0f)*(s%3==0?.5f:s%3==1?1.0f:2.0f);
    auto*x=d.take<uint16_t>(hx.size());auto*inverse=d.take<float>(slots);auto*dt=d.take<int32_t>(tiles.size());auto*db=d.take<int32_t>(bounds.size());auto*dm=d.take<int32_t>(map.size());auto*a=d.take<uint16_t>(count);auto*b=d.take<uint16_t>(count);
    put(x,hx);put(inverse,inv);put(dt,tiles);put(db,bounds);put(dm,map);
    lie_qwen_routed_request ref{LIE_QWEN_ROUTED_Q2_SCALED_HALF,10,48,uint32_t(tiles.size()),M,K,false},candidate=ref;candidate.operation=kCandidate;
    lie_qwen_routed_bindings ba{dw+G,nullptr,x,inverse,nullptr,dt,db,dm,dm,nullptr,a+offset},bb=ba;bb.output_half=b+offset;
    auto blank=[&]{ck(hipMemset(a,0x7f,count*2));ck(hipMemset(b,0x7f,count*2));};
    auto launch=[&]{need(lie_hip_qwen_routed(&ref,&ba,d.stream),"Parent refused");need(route(true,&candidate,&bb,d.stream),"Candidate refused");ck(hipGetLastError());};
    auto verify=[&](bool graph){
     const auto proof=q2_full_array_proof(out,witness,a,b,count,offset,slots,slot_expert,hw,hx,inv,cases);const double rms=proof[0],rel=proof[1];
     std::printf("{\"case\":%u,\"slots\":%u,\"experts\":%zu,\"tiles\":%zu,\"graph\":%s,\"values\":%zu,\"exact_bits\":true,\"guards\":true,\"required_stores\":true,\"fp64_samples\":32,\"fp64_relative_rms\":%.12g,\"fp64_relative_peak\":%.12g}\n",cases,slots,counts.size(),tiles.size(),graph?"true":"false",count,rms,rel);++cases;graphs+=graph;
    };
    blank();launch();ck(hipStreamSynchronize(d.stream));verify(false);
    if(index==8){
#if defined(LIE_Q2_CANDIDATE_WEIGHT_PANEL)
     q2_panel_fixture::capture_pack=true;
#endif
     blank();ck(hipStreamBeginCapture(d.stream,hipStreamCaptureModeGlobal));launch();ck(hipStreamEndCapture(d.stream,&d.graph));
#if defined(LIE_Q2_CANDIDATE_WEIGHT_PANEL)
     q2_panel_fixture::capture_pack=false;
#endif
#if defined(LIE_Q2_CANDIDATE_HALF_FRAGMENT) || defined(LIE_Q2_CANDIDATE_CODE_REUSE) || defined(LIE_Q2_CANDIDATE_PALETTE_STAGE) || defined(LIE_Q2_CANDIDATE_FIXED_SURFACE) || (defined(LIE_Q2_CANDIDATE_COMPACT_CODE_STAGE) || defined(LIE_Q2_CANDIDATE_WEIGHT_PANEL))
     size_t node_count=0;ck(hipGraphGetNodes(d.graph,nullptr,&node_count));
#if defined(LIE_Q2_CANDIDATE_WEIGHT_PANEL)
     need(node_count==3,"Expected native/pack/panel graph");
#else
     need(node_count==2,"Expected exactly two captured kernels");
#endif
     std::vector<hipGraphNode_t> nodes(node_count);ck(hipGraphGetNodes(d.graph,nodes.data(),&node_count));unsigned bound[2]{};void* functions[2]{};
#if defined(LIE_Q2_CANDIDATE_PALETTE_STAGE) || defined(LIE_Q2_CANDIDATE_FIXED_SURFACE) || (defined(LIE_Q2_CANDIDATE_COMPACT_CODE_STAGE) || defined(LIE_Q2_CANDIDATE_WEIGHT_PANEL))
     hipGraphNode_t arm_nodes[2]{};
#if defined(LIE_Q2_CANDIDATE_WEIGHT_PANEL)
     hipGraphNode_t pack_node{};
#endif
#endif
     lie_qwen_routed_plan expected{};need(lie_qwen_routed_plan_make(&ref,&expected),"Captured plan refused");
     for(auto node:nodes){
      hipGraphNodeType type{};ck(hipGraphNodeGetType(node,&type));need(type==hipGraphNodeTypeKernel,"Unexpected captured node type");
      hipKernelNodeParams param{};ck(hipGraphKernelNodeGetParams(node,&param));
#if defined(LIE_Q2_CANDIDATE_WEIGHT_PANEL)
      const char *packed_name=hipKernelNameRefByPtr(param.func,d.stream);
      if(packed_name&&std::strstr(packed_name,"Q2WeightPanelPackKernel")){need(!pack_node,"Duplicate pack node");pack_node=node;q2_panel_fixture::inspect_pack(node,d.stream,"matrix");continue;}
#endif
      need(param.func&&param.gridDim.x==expected.grid.x&&param.gridDim.y==expected.grid.y&&param.gridDim.z==expected.grid.z&&param.blockDim.x==expected.grid.threads&&param.blockDim.y==1&&param.blockDim.z==1&&param.sharedMemBytes==0,"Captured kernel geometry differs");
      const char* name=hipKernelNameRefByPtr(param.func,d.stream);need(name,"Captured kernel name unavailable");
      unsigned arm=2;
#if defined(LIE_Q2_CANDIDATE_WEIGHT_PANEL)
      if(std::strstr(name,"RoutedQ2WeightPanelKernel"))arm=1;
#elif (defined(LIE_Q2_CANDIDATE_COMPACT_CODE_STAGE) || defined(LIE_Q2_CANDIDATE_WEIGHT_PANEL))
      if(std::strstr(name,"RoutedQ2CompactCodeStageKernel"))arm=1;
#elif defined(LIE_Q2_CANDIDATE_FIXED_SURFACE)
      if(std::strstr(name,"RoutedQ2FixedSurfaceKernel"))arm=1;
#elif defined(LIE_Q2_CANDIDATE_PALETTE_STAGE)
      if(std::strstr(name,"RoutedQ2PaletteStageKernel"))arm=1;
#elif defined(LIE_Q2_CANDIDATE_CODE_REUSE)
      if(std::strstr(name,"RoutedQ2CodeReuseKernel"))arm=1;
#else
      if(std::strstr(name,"RoutedQ2HalfFragmentKernel"))arm=1;
#endif
      else if(std::strstr(name,"RoutedQ2HalfStorageKernel"))arm=0;
      need(arm<2&&bound[arm]++==0,"Wrong or duplicate captured numerical entry");functions[arm]=param.func;
#if defined(LIE_Q2_CANDIDATE_PALETTE_STAGE) || defined(LIE_Q2_CANDIDATE_FIXED_SURFACE) || (defined(LIE_Q2_CANDIDATE_COMPACT_CODE_STAGE) || defined(LIE_Q2_CANDIDATE_WEIGHT_PANEL))
      arm_nodes[arm]=node;
#endif
      std::printf("{\"kernel_binding\":true,\"arm\":%u,\"name\":\"%s\",\"grid\":[%u,%u,%u],\"threads\":%u}\n",arm,name,param.gridDim.x,param.gridDim.y,param.gridDim.z,param.blockDim.x);
#if defined(LIE_Q2_CANDIDATE_CODE_REUSE) || defined(LIE_Q2_CANDIDATE_PALETTE_STAGE) || defined(LIE_Q2_CANDIDATE_FIXED_SURFACE) || (defined(LIE_Q2_CANDIDATE_COMPACT_CODE_STAGE) || defined(LIE_Q2_CANDIDATE_WEIGHT_PANEL))
      const auto& binding=arm?bb:ba;
#if defined(LIE_Q2_CANDIDATE_FIXED_SURFACE)
      const std::vector<std::uintptr_t> values=arm?
        std::vector<std::uintptr_t>{reinterpret_cast<std::uintptr_t>(binding.weights),
          reinterpret_cast<std::uintptr_t>(binding.input),reinterpret_cast<std::uintptr_t>(binding.tiles),
          reinterpret_cast<std::uintptr_t>(binding.bounds),reinterpret_cast<std::uintptr_t>(binding.rows_out),
          reinterpret_cast<std::uintptr_t>(binding.output_half),reinterpret_cast<std::uintptr_t>(binding.inverse)}:
        std::vector<std::uintptr_t>{reinterpret_cast<std::uintptr_t>(binding.weights),
          reinterpret_cast<std::uintptr_t>(binding.input),reinterpret_cast<std::uintptr_t>(binding.tiles),
          reinterpret_cast<std::uintptr_t>(binding.bounds),reinterpret_cast<std::uintptr_t>(binding.rows_out),
          reinterpret_cast<std::uintptr_t>(binding.rows_out),0,reinterpret_cast<std::uintptr_t>(binding.output_half),
          0,M,K,reinterpret_cast<std::uintptr_t>(binding.inverse)};
#else
      const std::array<std::uintptr_t,12> values{
#if defined(LIE_Q2_CANDIDATE_WEIGHT_PANEL)
       reinterpret_cast<std::uintptr_t>(arm?static_cast<const void*>(q2_panel_fixture::mirror):binding.weights),
#else
       reinterpret_cast<std::uintptr_t>(binding.weights),
#endif
       reinterpret_cast<std::uintptr_t>(binding.input),
       reinterpret_cast<std::uintptr_t>(binding.tiles),reinterpret_cast<std::uintptr_t>(binding.bounds),
       reinterpret_cast<std::uintptr_t>(binding.rows_out),reinterpret_cast<std::uintptr_t>(binding.rows_out),
       0,reinterpret_cast<std::uintptr_t>(binding.output_half),0,M,K,
       reinterpret_cast<std::uintptr_t>(binding.inverse)};
#endif
      need(param.kernelParams,"Captured argument array missing");
#if defined(LIE_Q2_CANDIDATE_FIXED_SURFACE)
      std::vector<std::uintptr_t> actual_values(values.size());
#else
      std::array<std::uintptr_t,12> actual_values{};
#endif
      for(size_t i=0;i<values.size();++i){
       need(param.kernelParams[i],"Captured argument storage missing");
       std::memcpy(&actual_values[i],param.kernelParams[i],sizeof(actual_values[i]));
       need(actual_values[i]==values[i],"Captured borrowed argument differs");
      }
      std::printf("{\"argument_binding\":true,\"arm\":%u,\"actual\":[",arm);
      for(size_t i=0;i<values.size();++i)std::printf("%s%llu",i?",":"",static_cast<unsigned long long>(actual_values[i]));
      std::printf("],\"expected\":[");
      for(size_t i=0;i<values.size();++i)std::printf("%s%llu",i?",":"",static_cast<unsigned long long>(values[i]));
      std::printf("]}\n");
#endif
     }
     need(bound[0]==1&&bound[1]==1&&functions[0]!=functions[1],"Captured variants share a function");
#if defined(LIE_Q2_CANDIDATE_PALETTE_STAGE) || defined(LIE_Q2_CANDIDATE_FIXED_SURFACE) || (defined(LIE_Q2_CANDIDATE_COMPACT_CODE_STAGE) || defined(LIE_Q2_CANDIDATE_WEIGHT_PANEL))
#if defined(LIE_Q2_CANDIDATE_WEIGHT_PANEL)
     q2_panel_fixture::graph_dependencies(d.graph,arm_nodes[0],pack_node,arm_nodes[1]);
#else
     size_t edge_count=0;ck(hipGraphGetEdges(d.graph,nullptr,nullptr,&edge_count));
     need(edge_count==1,"Captured Q2 dependency count differs");
     hipGraphNode_t from{},to{};ck(hipGraphGetEdges(d.graph,&from,&to,&edge_count));
     need(from==arm_nodes[0]&&to==arm_nodes[1],"Captured Q2 dependency differs");
     std::puts("{\"dependency_binding\":true,\"from_arm\":0,\"to_arm\":1,\"edges\":1}");
#endif
#endif
#endif
     ck(hipGraphInstantiate(&d.replay,d.graph,nullptr,nullptr,0));
     for(unsigned pass=0;pass<3;++pass){for(auto&v:hx)v=half_bits(value(v)*-.5f+(pass+1)/16.0f);put(x,hx);blank();ck(hipGraphLaunch(d.replay,d.stream));ck(hipStreamSynchronize(d.stream));verify(true);}
    }
    if(index==7 || index==8){
     auto timed=[&](bool candidate_arm){
      const auto& request=candidate_arm?candidate:ref; const auto& binding=candidate_arm?bb:ba;
      constexpr unsigned repeats=kTimingRepeats;
      ck(hipStreamSynchronize(d.stream));
      // CPU archive/oracle work separates pairs. Condition each arm equally
      // immediately before timing; preserve the original unconditioned mode.
      for(unsigned it=0;it<kConditioningCalls;++it)need(route(candidate_arm,&request,&binding,d.stream),"Conditioning route refused");
      ck(hipGetLastError());ck(hipStreamSynchronize(d.stream));
      const auto start=std::chrono::steady_clock::now();
      for(unsigned it=0;it<repeats;++it)need(route(candidate_arm,&request,&binding,d.stream),"Timed route refused");
      ck(hipGetLastError());ck(hipStreamSynchronize(d.stream));
      return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/repeats;
     };
     for(unsigned sample=0;sample<8;++sample){
      blank();double native_ms=0,candidate_ms=0;
      if(sample&1){candidate_ms=timed(true);native_ms=timed(false);}else{native_ms=timed(false);candidate_ms=timed(true);}
      const unsigned check_case=cases;verify(false);++timings;
      std::printf("{\"timing\":true,\"pattern\":%u,\"sample\":%u,\"warmup\":%s,\"order\":\"%s\",\"native_ms\":%.12g,\"candidate_ms\":%.12g,\"repeats\":%u,\"case\":%u,\"route\":\"%s\",\"conditioning_calls\":%u}\n",index,sample,sample<2?"true":"false",sample&1?"BA":"AB",native_ms,candidate_ms,kTimingRepeats,check_case,kTimingRoute,kConditioningCalls);
     }
    }
#if defined(LIE_Q2_CANDIDATE_WEIGHT_PANEL)
    if(index==7||index==8){
     auto cold_verify=[&](unsigned ordinal){
      const auto proof=q2_full_array_proof(q2_panel_fixture::cold_archive,q2_panel_fixture::cold_witness,a,b,count,offset,slots,slot_expert,hw,hx,inv,ordinal);
      std::fprintf(q2_panel_fixture::meta,"{\"cold_case\":%u,\"pattern\":%u,\"slots\":%u,\"values\":%zu,\"offset\":%u,\"fp64_relative_rms\":%.12g,\"fp64_relative_peak\":%.12g}\n",ordinal,index,slots,count,offset,proof[0],proof[1]);
     };
     auto native_timed=[&]{
      ck(hipStreamSynchronize(d.stream));for(unsigned i=0;i<kConditioningCalls;++i)need(route(false,&ref,&ba,d.stream),"Cold control refused");ck(hipStreamSynchronize(d.stream));
      const auto start=std::chrono::steady_clock::now();for(unsigned i=0;i<kTimingRepeats;++i)need(route(false,&ref,&ba,d.stream),"Cold control timed refusal");ck(hipStreamSynchronize(d.stream));
      return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/kTimingRepeats;
     };
     auto panel_launch=[&]{need(route(true,&candidate,&bb,d.stream),"Cold consumer refused");};
     q2_panel_fixture::cold_timings(index,d.stream,native_timed,panel_launch,cold_verify,blank);
    }
#endif
    need(get(x,hx.size())==hx&&get(inverse,inv.size())==inv&&get(dt,tiles.size())==tiles&&get(db,bounds.size())==bounds&&get(dm,map.size())==map,"Borrowed input/map mutated");
    auto refuse=[&](lie_qwen_routed_request r,lie_qwen_routed_bindings binding){need(!route(true,&r,&binding,d.stream),"Invalid Q2 stage admitted");++refusals;};
    blank();auto invalid=candidate;invalid.m=M-1;refuse(invalid,bb);invalid=candidate;invalid.k=768;refuse(invalid,bb);invalid=candidate;invalid.tile_rows=16;refuse(invalid,bb);invalid=candidate;invalid.tile_rows=64;refuse(invalid,bb);invalid=candidate;invalid.packed=true;refuse(invalid,bb);invalid=candidate;invalid.tiles=0;refuse(invalid,bb);auto missing=bb;missing.inverse=nullptr;refuse(candidate,missing);missing=bb;missing.output_half=nullptr;refuse(candidate,missing);
    ck(hipStreamSynchronize(d.stream));for(auto v:get(b,count))need(v==0x7f7f,"Refused call wrote output");
    retirement_attempted=true;closed=d.close();all_closed=closed&&all_closed;need(closed,"Fixture retirement failed");
   }catch(...){if(!retirement_attempted)all_closed=d.close()&&all_closed;throw;}
  }
  need(get(dw,hw.size())==hw,"Encoded weights changed");witness.flush();need(bool(witness),"Witness write failed");
#if defined(LIE_Q2_CANDIDATE_LIVE_ACT) || defined(LIE_Q2_CANDIDATE_HALF_FRAGMENT) || defined(LIE_Q2_CANDIDATE_CODE_REUSE) || defined(LIE_Q2_CANDIDATE_PALETTE_STAGE) || defined(LIE_Q2_CANDIDATE_FIXED_SURFACE) || (defined(LIE_Q2_CANDIDATE_COMPACT_CODE_STAGE) || defined(LIE_Q2_CANDIDATE_WEIGHT_PANEL))
  passed=cases==33&&graphs==3&&refusals==112&&timings==16;
#else
  passed=cases==30&&graphs==3&&refusals==88&&timings==16;
#endif
 }catch(const std::exception&e){std::fprintf(stderr,"Q2 stage fixture: %s\n",e.what());}
#if defined(LIE_Q2_CANDIDATE_WEIGHT_PANEL)
 all_closed=q2_panel_fixture::close()&&all_closed;
#endif
 all_closed=weights.close()&&all_closed;bool archive=gzclose(out)==Z_OK;
 std::printf("{\"complete\":%s,\"cases\":%u,\"graph_replays\":%u,\"refusals\":%u,\"closed\":%s,\"archive_closed\":%s,\"performance_assessed\":true}\n",passed?"true":"false",cases,graphs,refusals,all_closed?"true":"false",archive?"true":"false");return passed&&all_closed&&archive?0:1;
}
