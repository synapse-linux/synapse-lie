// SPDX-License-Identifier: MIT
// Qualification-only mixed operator. Reuse the original encoder, numerical
// kernels, array archive and encoded-IQ2 FP64 oracle; no model inference.
#ifndef LIE_QUALIFICATION_IQ2_REAL_ROUTE_GPU_HPP
#define LIE_QUALIFICATION_IQ2_REAL_ROUTE_GPU_HPP
#include "iq2-real-route-fixture.h"
#include "iq2-real-route-data.h"
#include "capture-loaded-hip-code.hpp"
#include <array>
#include <memory>
static_assert(TileRows==64);
#if defined(LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC)
#include "iq2-feature-wide-graph.h"
static_assert(LIE_IQ2_FEATURE_CANDIDATE_TILE_ROWS==64 || LIE_IQ2_FEATURE_CANDIDATE_TILE_ROWS==128);
#endif
#if defined(LIE_IQ2_FEATURE_WAVE_OUTPUT_QUALIFIER)
#include "iq2-feature-wave-output-graph.h"
static_assert(LIE_IQ2_FEATURE_CANDIDATE_TILE_ROWS==128);
#endif
#if defined(LIE_IQ2_FEATURE_HEADER_REUSE_QUALIFIER)
#include "iq2-feature-same-shape-graph.h"
static_assert(LIE_IQ2_FEATURE_CANDIDATE_TILE_ROWS==128);
#elif defined(LIE_IQ2_FEATURE_HALF_STAGE_QUALIFIER)
#include "iq2-feature-same-shape-graph.h"
static_assert(LIE_IQ2_FEATURE_CANDIDATE_TILE_ROWS==128);
#endif
#if defined(LIE_IQ2_WEIGHT_ADDRESS_QUALIFIER)
#include "iq2-feature-same-shape-graph.h"
static_assert(LIE_IQ2_FEATURE_CANDIDATE_TILE_ROWS==128);
#endif
#if defined(LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC)
constexpr const char *RealNative=LIE_IQ2_FEATURE_NATIVE64_SYMBOL;
constexpr const char *RealCandidate=LIE_IQ2_FEATURE_CANDIDATE_SYMBOL;
constexpr unsigned RealCandidateThreads=256;
#elif defined(LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC) && LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC
constexpr const char *RealNative=LIE_IQ2_PAIRED_NATIVE_SYMBOL;
constexpr const char *RealCandidate=LIE_IQ2_PAIRED_CANDIDATE_SYMBOL;
constexpr unsigned RealCandidateThreads=128;
#else
constexpr const char *RealNative=LIE_IQ2_LIVE_NATIVE_SYMBOL;
constexpr const char *RealCandidate=LIE_IQ2_LIVE_CANDIDATE_SYMBOL;
constexpr unsigned RealCandidateThreads=256;
#endif
constexpr size_t RealValues=size_t(LIE_IQ2_REAL_SLOTS+13)*M+2*G+2;
constexpr size_t RealWeightBytes=size_t(Experts)*M*RowBytes;
struct RealBank {
 lie_iq2_real_fixture fixture{};
 unsigned char *gate=nullptr,*up=nullptr;
 int32_t *tiles=nullptr,*bounds=nullptr,*inputs=nullptr,*outputs=nullptr;
 uint32_t *result[2]{};
 std::array<std::array<unsigned char,RowBytes>,32> oracle_gate{},oracle_up{};
 std::vector<uint32_t> canonical;
};
static std::vector<unsigned char> real_weights(unsigned ordinal,bool up) {
 uint32_t seed=(0x2a91375bU^(ordinal*0x9e3779b9U))^(up?0x61707865U:0U);
 std::vector<unsigned char>w(RealWeightBytes+2*G,up?0x53:0xa7);
 for(size_t off=G;off<G+RealWeightBytes;off+=66){
  uint16_t d=half_bits((word(seed)&1?-1.f:1.f)*std::ldexp(1.f+float(word(seed)&15)/16.f,-9-int(word(seed)%4)));
  std::memcpy(w.data()+off,&d,2);
  for(unsigned q=0;q<8;++q){uint32_t indices=word(seed),signs=word(seed);
   std::memcpy(w.data()+off+2+q*8,&indices,4);std::memcpy(w.data()+off+6+q*8,&signs,4);}
 }
 return w;
}
static lie_qwen_routed_bindings real_bindings(const RealBank&b,const __half*x,unsigned arm,bool wide) {
 return {b.gate+G,b.up+G,x+G,nullptr,nullptr,
  b.tiles+b.fixture.route.pair_offset+(wide?0:b.fixture.route.pair_tiles),
  b.bounds,b.inputs,b.outputs,b.result[arm]+G,nullptr};
}
static lie_qwen_routed_request real_request(const RealBank&b,bool wide) {
 return {LIE_QWEN_ROUTED_IQ2_PAIR,16,wide?128u:64u,
  wide?b.fixture.route.pair_tiles:b.fixture.route.tail_tiles,M,K,false};
}
static void real_launch(const RealBank&b,const __half*x,unsigned arm,hipStream_t stream) {
 auto wide=real_request(b,true),tail=real_request(b,false);
 auto wb=real_bindings(b,x,arm,true),tb=real_bindings(b,x,arm,false);
#if defined(LIE_IQ2_WEIGHT_ADDRESS_QUALIFIER)
 need(arm?LIE_IQ2_WEIGHT_ENTRY(&wide,&wb,stream):
      lie_hip_qwen_iq2_feature_wide128(&wide,&wb,stream),"Wide weight-address route refused");
 need(lie_hip_qwen_routed(&tail,&tb,stream),"Native tail refused");
#elif defined(LIE_IQ2_FEATURE_HEADER_REUSE_QUALIFIER)
 need(arm?lie_qualify_iq2_feature_header_reuse(&wide,&wb,stream):
      lie_hip_qwen_iq2_feature_wide128(&wide,&wb,stream),"Wide header-reuse route refused");
 need(lie_hip_qwen_routed(&tail,&tb,stream),"Native tail refused");
#elif defined(LIE_IQ2_FEATURE_HALF_STAGE_QUALIFIER)
 need(arm?lie_qualify_iq2_feature_half_stage(&wide,&wb,stream):
      lie_hip_qwen_iq2_feature_wide128(&wide,&wb,stream),"Wide producer-stage route refused");
 need(lie_hip_qwen_routed(&tail,&tb,stream),"Native tail refused");
#elif defined(LIE_IQ2_FEATURE_WAVE_OUTPUT_QUALIFIER)
 need(arm?lie_qualify_iq2_feature_wave_output(&wide,&wb,stream):
      lie_hip_qwen_iq2_feature_wide128(&wide,&wb,stream),"Wide wave-output route refused");
 need(lie_hip_qwen_routed(&tail,&tb,stream),"Native tail refused");
#elif defined(LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC)
 bool changed_wide=arm!=0 && LIE_IQ2_FEATURE_CANDIDATE_TILE_ROWS==128;
 bool changed_tail=arm!=0 && LIE_IQ2_FEATURE_CANDIDATE_TILE_ROWS==64;
 #if LIE_IQ2_FEATURE_CANDIDATE_TILE_ROWS==128
 need(changed_wide?lie_hip_qwen_iq2_feature_wide128(&wide,&wb,stream):lie_hip_qwen_routed_iq2_direct_commit(&wide,&wb,stream),"Wide feature route refused");
 need(!changed_tail && lie_hip_qwen_routed(&tail,&tb,stream),"Native tail refused");
 #else
 need(!changed_wide && lie_hip_qwen_routed_iq2_direct_commit(&wide,&wb,stream),"Native wide refused");
 need(changed_tail?lie_hip_qwen_iq2_feature_wide64(&tail,&tb,stream):lie_hip_qwen_routed(&tail,&tb,stream),"Tail feature route refused");
 #endif
#else
 need(lie_hip_qwen_routed_iq2_direct_commit(&wide,&wb,stream),"Native wide refused");
 need(route(arm!=0,&tail,&tb,stream),"Tail refused");
#endif
}
#if defined(LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC)
#include "iq2-feature-wide-real-graph.hpp"
#else
static void real_graph_binding(Device&d,const std::vector<RealBank>&banks,const __half*x) {
 size_t count=0;ck(hipGraphGetNodes(d.graph,nullptr,&count));need(count==192,"Wrong mixed graph node count");
 size_t roots=0;ck(hipGraphGetRootNodes(d.graph,nullptr,&roots));need(roots==1,"Mixed graph must be ordered");
 hipGraphNode_t current{};ck(hipGraphGetRootNodes(d.graph,&current,&roots));
 for(unsigned i=0;i<192;++i){
  unsigned arm=i/96,ordinal=(i%96)/2;bool wide=(i%2)==0;
  hipGraphNodeType type;ck(hipGraphNodeGetType(current,&type));need(type==hipGraphNodeTypeKernel,"Unexpected graph node");
  hipKernelNodeParams node{};ck(hipGraphKernelNodeGetParams(current,&node));
  const char*name=hipKernelNameRefByPtr(node.func,d.stream);const char*expected=wide?LIE_REAL_WIDE_SYMBOL:arm?RealCandidate:RealNative;
  auto request=real_request(banks[ordinal],wide);auto b=real_bindings(banks[ordinal],x,arm,wide);
  need(name&&!std::strcmp(name,expected)&&node.kernelParams,"Wrong mixed graph function");
  need(node.gridDim.x==10&&node.gridDim.y==request.tiles&&node.gridDim.z==1&&
   node.blockDim.x==(wide||!arm?256:RealCandidateThreads)&&node.blockDim.y==1&&node.blockDim.z==1,"Wrong mixed graph geometry");
  const void*args[]={b.weights,b.input,b.tiles,b.bounds,b.rows_in,b.rows_out,nullptr,b.output,nullptr};
  for(unsigned a=0;a<9;++a)need(*static_cast<const void*const*>(node.kernelParams[a])==args[a],"Mixed graph borrowed pointer differs");
  need(*static_cast<const size_t*>(node.kernelParams[9])==M&&
   *static_cast<const size_t*>(node.kernelParams[10])==K&&
   *static_cast<const void*const*>(node.kernelParams[11])==b.up,"Mixed graph scalar/up binding differs");
  size_t next=0;ck(hipGraphNodeGetDependentNodes(current,nullptr,&next));need(next==(i==191?0u:1u),"Mixed graph dependency differs");
  if(next){hipGraphNode_t successor{};ck(hipGraphNodeGetDependentNodes(current,&successor,&next));current=successor;}
 }
 std::printf("{\"binding\":\"iq2-real-mixed-graph-v1\",\"nodes\":192,\"wide\":\"%s\",\"native_tail\":\"%s\",\"candidate_tail\":\"%s\",\"candidate_threads\":%u,\"all_pointers_scalars_and_dependencies_checked\":true}\n",LIE_REAL_WIDE_SYMBOL,RealNative,RealCandidate,RealCandidateThreads);
}
#endif

int main(int argc,char**argv) {
#if defined(LIE_IQ2_WEIGHT_ADDRESS_QUALIFIER)
 if(argc==2&&!std::strcmp(argv[1],"--build-info")){
  std::printf("{\"synthetic\":true,\"model_inference\":false,\"real_route_records\":48,\"operator\":\"%s\",\"target\":\"gfx1151\",\"candidate_tile_rows\":128,\"candidate_features\":128,\"native_features\":128,\"native_tail_features\":64,\"threads\":256,\"weight_banks\":48,\"performance_assessed\":false}\n",LIE_IQ2_WEIGHT_OPERATOR);return 0;}
#elif defined(LIE_IQ2_FEATURE_HEADER_REUSE_QUALIFIER)
 if(argc==2&&!std::strcmp(argv[1],"--build-info")){
  std::printf("{\"synthetic\":true,\"model_inference\":false,\"real_route_records\":48,\"operator\":\"iq2-feature-header-reuse-real\",\"target\":\"gfx1151\",\"candidate_tile_rows\":128,\"candidate_features\":128,\"native_features\":128,\"native_tail_features\":64,\"threads\":256,\"weight_banks\":48,\"performance_assessed\":false}\n");return 0;}
#elif defined(LIE_IQ2_FEATURE_HALF_STAGE_QUALIFIER)
 if(argc==2&&!std::strcmp(argv[1],"--build-info")){
  std::printf("{\"synthetic\":true,\"model_inference\":false,\"real_route_records\":48,\"operator\":\"iq2-feature-half-stage-real\",\"target\":\"gfx1151\",\"candidate_tile_rows\":128,\"candidate_features\":128,\"native_features\":128,\"native_tail_features\":64,\"threads\":256,\"weight_banks\":48,\"performance_assessed\":false}\n");return 0;}
#elif defined(LIE_IQ2_FEATURE_WAVE_OUTPUT_QUALIFIER)
 if(argc==2&&!std::strcmp(argv[1],"--build-info")){
  std::printf("{\"synthetic\":true,\"model_inference\":false,\"real_route_records\":48,\"operator\":\"iq2-feature-wave-output-real\",\"target\":\"gfx1151\",\"candidate_tile_rows\":128,\"candidate_features\":128,\"native_features\":128,\"native_tail_features\":64,\"threads\":256,\"weight_banks\":48,\"performance_assessed\":false}\n");return 0;}
#elif defined(LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC)
 if(argc==2&&!std::strcmp(argv[1],"--build-info")){
  std::printf("{\"synthetic\":true,\"model_inference\":false,\"real_route_records\":48,\"operator\":\"iq2-feature-wide-real\",\"target\":\"gfx1151\",\"candidate_tile_rows\":%u,\"candidate_features\":128,\"native_features\":64,\"threads\":256,\"weight_banks\":48,\"performance_assessed\":false}\n",LIE_IQ2_FEATURE_CANDIDATE_TILE_ROWS);return 0;}
#endif
 if(argc==2&&!std::strcmp(argv[1],"--build-info")){
  std::printf("{\"synthetic\":true,\"model_inference\":false,\"real_route_records\":48,\"operator\":\"%s\",\"target\":\"gfx1151\",\"weight_banks\":48,\"encoded_weight_bytes\":%zu,\"performance_assessed\":false}\n",operator_name,48*2*(RealWeightBytes+2*G));return 0;}
 bool profile=argc==4&&!std::strcmp(argv[1],"--profile");
 if(argc!=4||(!profile&&std::strcmp(argv[1],"--qualify"))||
    (std::strcmp(argv[3],"0")&&std::strcmp(argv[3],"1")))return 2;
 unsigned gather=unsigned(argv[3][0]-'0');gzFile out=nullptr;
 std::ofstream witness;
 if(!profile){int fd=open(argv[2],O_CREAT|O_EXCL|O_WRONLY,0600);if(fd<0)return 2;out=gzdopen(fd,"wb1");if(!out){close(fd);return 2;}
  witness.open(std::string(argv[2])+".witness.jsonl");witness<<std::setprecision(17);}
 Device d;bool passed=false;unsigned cases=0,graphs=0,timings=0;
 try {
  hipDeviceProp_t properties{};ck(hipGetDeviceProperties(&properties,0));
  need(!std::strncmp(properties.gcnArchName,"gfx1151",7)&&properties.warpSize==32,"Wrong real-route target");
  ck(hipStreamCreate(&d.stream));std::vector<RealBank>banks(48);
  std::vector<uint16_t>hx(size_t(XRows)*K+2*G,0x3555);uint32_t input_seed=0x58433321;
  for(size_t i=G;i<hx.size()-G;++i)hx[i]=half_bits(float(int(word(input_seed)%257)-128)/64.f);
  const auto original_x=hx;auto*x=d.take<__half>(hx.size());ck(hipMemcpy(x,hx.data(),hx.size()*2,hipMemcpyHostToDevice));
  std::vector<uint32_t>poison(RealValues,Poison);
  for(unsigned index=0;index<48;++index){
   auto&b=banks[index];need(lie_iq2_real_fixture_make(lie_real_counts[index],index+1,gather,&b.fixture),"C17 real route refused");
   need(b.fixture.map_tiles==lie_real_maps[index].size&&!std::memcmp(b.fixture.map,lie_real_maps[index].data,b.fixture.map_tiles*4),"Real map differs");
   need(b.fixture.route.pair_tiles&&b.fixture.route.tail_tiles,"Empty real operator span");
   for(unsigned u=0;u<2;++u){auto w=real_weights(index+1,u!=0);auto*gpu=d.take<unsigned char>(w.size());put(gpu,w);(u?b.up:b.gate)=gpu;
    for(unsigned j=0;j<32;++j){unsigned slot=(j*9973u)%LIE_IQ2_REAL_SLOTS,row=(j*67u+13)%M;
     auto&target=u?b.oracle_up[j]:b.oracle_gate[j];std::memcpy(target.data(),w.data()+G+(size_t(b.fixture.expert_for_slot[slot])*M+row)*RowBytes,RowBytes);}}
   b.tiles=d.take<int32_t>(b.fixture.map_tiles);ck(hipMemcpy(b.tiles,b.fixture.map,b.fixture.map_tiles*4,hipMemcpyHostToDevice));
   b.bounds=d.take<int32_t>(513);ck(hipMemcpy(b.bounds,b.fixture.bounds,513*4,hipMemcpyHostToDevice));
   b.inputs=d.take<int32_t>(b.fixture.padded_rows);b.outputs=d.take<int32_t>(b.fixture.padded_rows);
   ck(hipMemcpy(b.inputs,b.fixture.rows_in,b.fixture.padded_rows*4,hipMemcpyHostToDevice));ck(hipMemcpy(b.outputs,b.fixture.rows_out,b.fixture.padded_rows*4,hipMemcpyHostToDevice));
   for(unsigned arm=0;arm<2;++arm){b.result[arm]=d.take<uint32_t>(RealValues);put(b.result[arm],poison);}
   std::printf("{\"route\":true,\"ordinal\":%u,\"wide_tiles\":%u,\"tail_tiles\":%u,\"down_tiles\":%u,\"map_tiles\":%zu,\"padded_rows\":%zu,\"gather_mode\":%u}\n",index+1,b.fixture.route.pair_tiles,b.fixture.route.tail_tiles,b.fixture.route.down_tiles,b.fixture.map_tiles,b.fixture.padded_rows,gather);
  }
  std::printf("{\"workload\":\"real48counts-synthetic-operands\",\"data_sha256\":\"%s\",\"gather_mode\":%u,\"distinct_weight_banks\":48,\"wide_before_tail\":true,\"model_inference\":false}\n",lie_real_route_data_sha256,gather);
  auto full=[&](unsigned arm){for(const auto&b:banks)real_launch(b,x,arm,d.stream);ck(hipGetLastError());};
  if(profile){full(0);full(1);ck(hipStreamSynchronize(d.stream));passed=true;}
  else {
   auto verify=[&](unsigned index,int reference,bool changed){auto&b=banks[index];auto a=get(b.result[0],RealValues),c=get(b.result[1],RealValues);need(a==c,"Complete mixed output differs");
#if defined(LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC)
    if(changed)need(a!=b.canonical,"Changed input was ignored");
#endif
    if(reference>=0){need(a==b.canonical,"Timed mixed arrays differ from reference");const uint64_t header[5]={cases,LIE_IQ2_REAL_SLOTS,G,0,uint64_t(reference)};bytes(out,header,sizeof(header));
     std::printf("{\"case\":%u,\"ordinal\":%u,\"kind\":\"timed_reference\",\"reference\":%d,\"exact_bits\":true}\n",cases,index+1,reference);++cases;return;}
    pair(out,cases,LIE_IQ2_REAL_SLOTS,G,a,c);double peak=0;
    for(size_t i=0;i<RealValues;++i){if(i<G||i>=G+size_t(LIE_IQ2_REAL_SLOTS)*M)need(a[i]==Poison,"Mixed output guard write");else{float f=std::bit_cast<float>(a[i]);need(a[i]!=Poison&&std::isfinite(f),"Missing/nonfinite mixed output");peak=std::max(peak,double(std::abs(f)));}}
    double err=0,norm=0,maxerr=0;
    for(unsigned j=0;j<32;++j){unsigned slot=(j*9973u)%LIE_IQ2_REAL_SLOTS,row=(j*67u+13)%M;
     auto*gw=b.oracle_gate[j].data();auto*uw=b.oracle_up[j].data();const uint16_t*in=hx.data()+G+size_t(b.fixture.input_for_slot[slot])*K;
     double gd=0,ud=0;for(unsigned k=0;k<K;++k){double v=value(in[k]);gd+=double(decode(gw,k))*v;ud+=double(decode(uw,k))*v;}
     double expected=gd*ud/(1.0+std::exp(-gd));uint32_t bits=a[G+size_t(slot)*M+row];double error=double(std::bit_cast<float>(bits))-expected;err+=error*error;norm+=expected*expected;maxerr=std::max(maxerr,std::abs(error));
     witness<<"{\"case\":"<<cases<<",\"slot\":"<<slot<<",\"row\":"<<row<<",\"offset\":"<<G<<",\"output_bits\":"<<bits<<",\"gate_weights\":[";
     for(unsigned k=0;k<RowBytes;++k){if(k)witness<<",";witness<<unsigned(gw[k]);}witness<<"],\"up_weights\":[";
     for(unsigned k=0;k<RowBytes;++k){if(k)witness<<",";witness<<unsigned(uw[k]);}witness<<"],\"input_bits\":[";
     for(unsigned k=0;k<K;++k){if(k)witness<<",";witness<<in[k];}witness<<"]}\n";
    }
    double rms=std::sqrt(err/std::max(norm,1e-30)),relative=maxerr/std::max(peak,1e-30);need(rms<=.002&&relative<=.002,"Mixed encoded FP64 rejected");
    std::printf("{\"case\":%u,\"ordinal\":%u,\"kind\":\"%s\",\"slots\":20480,\"offset\":16,\"values\":%zu,\"fp64_samples\":32,\"fp64_relative_rms\":%.12g,\"fp64_relative_peak\":%.12g,\"exact_bits\":true,\"guards\":true,\"required_stores\":true}\n",cases,index+1,changed?"changed_graph":"numeric",RealValues,rms,relative);
    if(!changed)b.canonical=std::move(a);++cases;
   };
   full(0);full(1);ck(hipStreamSynchronize(d.stream));for(unsigned i=0;i<48;++i)verify(i,-1,false);
   ck(hipStreamBeginCapture(d.stream,hipStreamCaptureModeGlobal));full(0);full(1);ck(hipStreamEndCapture(d.stream,&d.graph));
   real_graph_binding(d,banks,x);ck(hipGraphInstantiate(&d.replay,d.graph,nullptr,nullptr,0));
   const unsigned changed_ordinals[]={0,23,47};
   for(unsigned graph=0;graph<3;++graph){for(size_t i=G;i<hx.size()-G;++i)hx[i]=half_bits(float(int(word(input_seed)%129)-64)/32.f);
    ck(hipMemcpy(x,hx.data(),hx.size()*2,hipMemcpyHostToDevice));for(auto&b:banks)for(unsigned arm=0;arm<2;++arm)put(b.result[arm],poison);
    ck(hipGraphLaunch(d.replay,d.stream));ck(hipStreamSynchronize(d.stream));verify(changed_ordinals[graph],-1,true);++graphs;}
   hx=original_x;ck(hipMemcpy(x,hx.data(),hx.size()*2,hipMemcpyHostToDevice));
   auto timed=[&](unsigned arm){ck(hipStreamSynchronize(d.stream));for(unsigned warm=0;warm<2;++warm)full(arm);ck(hipStreamSynchronize(d.stream));
    auto begin=std::chrono::steady_clock::now();for(unsigned rep=0;rep<3;++rep)full(arm);ck(hipStreamSynchronize(d.stream));return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count()/3;};
   for(unsigned sample=0;sample<8;++sample){for(auto&b:banks)for(unsigned arm=0;arm<2;++arm)put(b.result[arm],poison);
    double a,c;if(sample&1){c=timed(1);a=timed(0);}else{a=timed(0);c=timed(1);}unsigned first=cases;
    for(unsigned i=0;i<48;++i)verify(i,int(i),false);++timings;
    std::printf("{\"timing\":true,\"sample\":%u,\"warmup\":%s,\"order\":\"%s\",\"native_ms\":%.12g,\"candidate_ms\":%.12g,\"repeats\":3,\"conditioning_passes\":2,\"route\":\"eager48wide-before-tail-distinct-banks\",\"reference_first_case\":%u,\"verified_ordinals\":48}\n",sample,sample<2?"true":"false",sample&1?"BA":"AB",a,c,first);}
   witness.flush();need(bool(witness),"Mixed witness write failed");passed=cases==435&&graphs==3&&timings==8;
  }
#if defined(LIE_QWEN_IQ2_FEATURE_WIDE_DIAGNOSTIC)
  if(!profile){
   const bool wide=LIE_IQ2_FEATURE_CANDIDATE_TILE_ROWS==128;
   auto valid=real_request(banks[0],wide);auto original=real_bindings(banks[0],x,1,wide);
   const auto saved=get(banks[0].result[1],RealValues);unsigned refusals=0;
   for(unsigned defect=0;defect<21;++defect){
    auto request=valid;auto binding=original;
    const lie_qwen_routed_request*rp=&request;const lie_qwen_routed_bindings*bp=&binding;
    switch(defect){
     case 0:--request.m;break;case 1:request.k=2304;break;
     case 2:request.tile_rows=wide?64:128;break;case 3:request.packed=true;break;
     case 4:request.tiles=0;break;case 5:request.storage_type=10;break;
     case 6:binding.up=nullptr;break;case 7:binding.weights=nullptr;break;
     case 8:binding.input=nullptr;break;case 9:binding.output=nullptr;break;
     case 10:binding.bounds=nullptr;break;case 11:binding.rows_in=nullptr;break;
     case 12:binding.rows_out=nullptr;break;case 13:binding.tiles=nullptr;break;
     case 14:request.m=768;break;case 15:request.operation=LIE_QWEN_ROUTED_F16_PAIR;break;
     case 16:rp=nullptr;break;case 17:bp=nullptr;break;
     case 18:request.m=0;break;case 19:request.k=0;break;case 20:request.tile_rows=32;break;
    }
#if defined(LIE_IQ2_WEIGHT_ADDRESS_QUALIFIER)
    need(!LIE_IQ2_WEIGHT_ENTRY(rp,bp,d.stream),"Invalid weight-address binding admitted");
#elif defined(LIE_IQ2_FEATURE_HEADER_REUSE_QUALIFIER)
    need(!lie_qualify_iq2_feature_header_reuse(rp,bp,d.stream),"Invalid header-reuse binding admitted");
#elif defined(LIE_IQ2_FEATURE_HALF_STAGE_QUALIFIER)
    need(!lie_qualify_iq2_feature_half_stage(rp,bp,d.stream),"Invalid producer-stage binding admitted");
#elif defined(LIE_IQ2_FEATURE_WAVE_OUTPUT_QUALIFIER)
    need(!lie_qualify_iq2_feature_wave_output(rp,bp,d.stream),"Invalid wave-output binding admitted");
#elif LIE_IQ2_FEATURE_CANDIDATE_TILE_ROWS==64
    need(!lie_hip_qwen_iq2_feature_wide64(rp,bp,d.stream),"Invalid feature-wide64binding admitted");
#else
    need(!lie_hip_qwen_iq2_feature_wide128(rp,bp,d.stream),"Invalid feature-wide128binding admitted");
#endif
    ++refusals;
   }
   ck(hipStreamSynchronize(d.stream));need(get(banks[0].result[1],RealValues)==saved,"Refused call wrote output");
   need(refusals==21,"Missing feature binding refusals");
   std::printf("{\"device_binding_refusals\":%u,\"output_unchanged\":true}\n",refusals);
  }
#endif
  // Exact synthetic borrowed-weight regeneration/readback, outside all timing.
  for(unsigned i=0;i<48;++i){const auto&b=banks[i];for(unsigned u=0;u<2;++u){auto expected=real_weights(i+1,u!=0);need(get(u?b.up:b.gate,expected.size())==expected,"Synthetic encoded bank changed");}
   need(get(b.tiles,b.fixture.map_tiles)==std::vector<int32_t>(b.fixture.map,b.fixture.map+b.fixture.map_tiles),"Mixed descriptors changed");
   need(get(b.bounds,513)==std::vector<int32_t>(b.fixture.bounds,b.fixture.bounds+513),"Mixed bounds changed");
   need(get(b.inputs,b.fixture.padded_rows)==std::vector<int32_t>(b.fixture.rows_in,b.fixture.rows_in+b.fixture.padded_rows),"Mixed inputs changed");
   need(get(b.outputs,b.fixture.padded_rows)==std::vector<int32_t>(b.fixture.rows_out,b.fixture.rows_out+b.fixture.padded_rows),"Mixed outputs changed");}
  auto actual_x=get(reinterpret_cast<uint16_t*>(x),hx.size());need(actual_x==hx,"Borrowed input changed");
 }catch(const std::exception&e){passed=false;std::fprintf(stderr,"Real mixed IQ2: %s\n",e.what());}
 bool closed=d.close(),archive=profile||gzclose(out)==Z_OK;
 if(passed&&closed&&archive){try{const char*images=std::getenv("LIE_DIAG_CODEOBJECT_DIRECTORY");need(images&&*images,"Expected three image roles missing");lie::qualify::capture_loaded_images(std::filesystem::path(images),true);}catch(const std::exception&e){passed=false;std::fprintf(stderr,"Mixed images: %s\n",e.what());}}
 std::printf("{\"complete\":%s,\"cases\":%u,\"graph_replays\":%u,\"timings\":%u,\"closed\":%s,\"archive_closed\":%s,\"profiled\":%s,\"borrowed_synthetic_bytes_verified\":%s,\"model_inference\":false}\n",passed?"true":"false",cases,graphs,timings,closed?"true":"false",archive?"true":"false",profile?"true":"false",passed?"true":"false");
 return passed&&closed&&archive?0:1;
}
#endif
