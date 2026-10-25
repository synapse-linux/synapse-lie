// SPDX-License-Identifier: MIT
// Synthetic original-IQ2 paired projection/SwiGLU qualifier; no model inference.
#include "lie/hip_qwen_routed.h"
#include "iq2_oracle_grid.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <zlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
#include <numeric>
#include <stdexcept>
#include <vector>
static void need(bool v,const char*m){if(!v)throw std::runtime_error(m);}
static void ck(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
struct Device {
 std::vector<void*>buffers;hipStream_t stream=nullptr;hipGraph_t graph=nullptr;hipGraphExec_t replay=nullptr;
 template<class T>T*take(size_t n){void*p=nullptr;ck(hipMalloc(&p,n*sizeof(T)));buffers.push_back(p);return static_cast<T*>(p);}
 bool close(){bool ok=hipDeviceSynchronize()==hipSuccess;if(replay&&hipGraphExecDestroy(replay)!=hipSuccess)ok=false;if(graph&&hipGraphDestroy(graph)!=hipSuccess)ok=false;if(stream&&hipStreamDestroy(stream)!=hipSuccess)ok=false;for(void*p:buffers)if(hipFree(p)!=hipSuccess)ok=false;return ok;}
};
template<class T>static void put(T*d,const std::vector<T>&h){ck(hipMemcpy(d,h.data(),h.size()*sizeof(T),hipMemcpyHostToDevice));}
template<class T>static std::vector<T>get(T*d,size_t n){std::vector<T>v(n);ck(hipMemcpy(v.data(),d,n*sizeof(T),hipMemcpyDeviceToHost));return v;}
static uint32_t word(uint32_t&s){s^=s<<13;s^=s>>17;s^=s<<5;return s;}
static uint16_t half_bits(float x){return std::bit_cast<uint16_t>(__float2half_rn(x));}
static float value(uint16_t x){return __half2float(std::bit_cast<__half>(x));}
static uint32_t read32(const unsigned char*p){uint32_t x;std::memcpy(&x,p,4);return x;}
static float decode(const unsigned char*w,unsigned k){
 const auto*b=w+(k/256)*66;uint16_t d;std::memcpy(&d,b,2);const unsigned group=(k%256)/32,slice=(k%32)/8,j=k%8;
 const uint32_t indices=read32(b+2+group*8),sg=read32(b+6+group*8);const unsigned code=(indices>>(8*slice))&255,seven=(sg>>(7*slice))&127;
 const unsigned signs=seven|((std::popcount(seven)&1)<<7);float magnitude=float((lie_iq2_oracle::grid[code]>>(8*j))&255);if(signs&(1<<j))magnitude=-magnitude;
 const float scale=value(half_bits(value(d)*float(2*(sg>>28)+1)*.125f));return value(half_bits(std::fma(magnitude,scale,0.0f)));
}
static void bytes(gzFile f,const void*p,size_t n){auto*b=static_cast<const unsigned char*>(p);while(n){unsigned k=std::min<size_t>(n,1<<20);need(gzwrite(f,b,k)==int(k),"Archive write");b+=k;n-=k;}}
static void pair(gzFile f,unsigned trial,unsigned slots,unsigned offset,const std::vector<uint32_t>&a,const std::vector<uint32_t>&b){
 uint64_t h[4]={trial,slots,offset,a.size()};bytes(f,h,sizeof(h));for(size_t off=0;off<a.size()*4;off+=16384){size_t n=std::min<size_t>(16384,a.size()*4-off);bytes(f,reinterpret_cast<const unsigned char*>(a.data())+off,n);bytes(f,reinterpret_cast<const unsigned char*>(b.data())+off,n);}
}
constexpr unsigned M=640,K=2560,G=16,Experts=512,XRows=2048,RowBytes=660,Poison=0x7fc1aa55U;
#if defined(LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC) && LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC
#if defined(LIE_QWEN_IQ2_LIVE_EPILOGUE_DIAGNOSTIC) && LIE_QWEN_IQ2_LIVE_EPILOGUE_DIAGNOSTIC
#error "One IQ2 numerical hypothesis per fixture"
#endif
#include "iq2-paired-wave-probe.h"
#include "iq2-paired-wave-symbols.h"
static constexpr unsigned TileRows=LIE_IQ2_PAIRED_WAVE_TILE_ROWS;
static_assert(TileRows==64 || TileRows==128);
static constexpr const char*operator_name=TileRows==64?"iq2-paired-wave64":"iq2-paired-wave128";
static bool route(bool candidate,const lie_qwen_routed_request*r,const lie_qwen_routed_bindings*b,void*s){
 if(candidate)return TileRows==64?lie_hip_qwen_iq2_paired_wave64(r,b,s):lie_hip_qwen_iq2_paired_wave128(r,b,s);
 return TileRows==64?lie_hip_qwen_routed(r,b,s):lie_hip_qwen_routed_iq2_direct_commit(r,b,s);
}
#elif defined(LIE_QWEN_IQ2_LIVE_EPILOGUE_DIAGNOSTIC) && LIE_QWEN_IQ2_LIVE_EPILOGUE_DIAGNOSTIC
#include "iq2-live-epilogue-probe.h"
#include "iq2-live-epilogue-symbols.h"
static constexpr unsigned TileRows = LIE_IQ2_LIVE_EPILOGUE_TILE_ROWS;
static_assert(TileRows == 64 || TileRows == 128);
static constexpr const char *operator_name = TileRows == 64 ? "iq2-live-epilogue64" : "iq2-live-epilogue128";
static bool route(bool candidate,const lie_qwen_routed_request*r,const lie_qwen_routed_bindings*b,void*s){
 if(candidate)return TileRows==64?lie_hip_qwen_iq2_live_epilogue64(r,b,s):lie_hip_qwen_iq2_live_epilogue128(r,b,s);
 return TileRows==64?lie_hip_qwen_routed(r,b,s):lie_hip_qwen_routed_iq2_direct_commit(r,b,s);
}
#elif defined(LIE_QWEN_IQ2_NARROW_COMMIT_DIAGNOSTIC) && LIE_QWEN_IQ2_NARROW_COMMIT_DIAGNOSTIC
#include "iq2-narrow-commit-probe.h"
static constexpr unsigned TileRows = 64;
static constexpr const char *operator_name = "iq2-direct-commit-narrow";
static bool route(bool candidate,const lie_qwen_routed_request*r,const lie_qwen_routed_bindings*b,void*s){return candidate?lie_hip_qwen_routed_iq2_narrow_commit(r,b,s):lie_hip_qwen_routed(r,b,s);}
#elif defined(LIE_QWEN_IQ2_DIRECT_COMMIT_DIAGNOSTIC) && LIE_QWEN_IQ2_DIRECT_COMMIT_DIAGNOSTIC
#include "iq2-commit-probe.h"
static constexpr unsigned TileRows = 128;
static constexpr const char *operator_name = "iq2-direct-commit";
static bool route(bool candidate,const lie_qwen_routed_request*r,const lie_qwen_routed_bindings*b,void*s){return candidate?lie_hip_qwen_routed_iq2_direct_commit(r,b,s):lie_hip_qwen_routed(r,b,s);}
#else
static constexpr unsigned TileRows = 128;
static constexpr const char *operator_name = "iq2-halfwave";
static bool route(bool candidate,const lie_qwen_routed_request*r,const lie_qwen_routed_bindings*b,void*s){return candidate?lie_hip_qwen_routed_iq2_halfwave(r,b,s):lie_hip_qwen_routed(r,b,s);}
#endif
#if (defined(LIE_QWEN_IQ2_LIVE_EPILOGUE_DIAGNOSTIC) && LIE_QWEN_IQ2_LIVE_EPILOGUE_DIAGNOSTIC) || (defined(LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC) && LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC)
#define LIE_IQ2_WIDTH_CONTROLLED_FIXTURE 1
#else
#define LIE_IQ2_WIDTH_CONTROLLED_FIXTURE 0
#endif
#if defined(LIE_IQ2_REAL_ROUTE_ENVELOPE) && LIE_IQ2_REAL_ROUTE_ENVELOPE
#include "iq2-real-route-gpu.hpp"
#else
int main(int argc,char**argv){
 if(argc==2&&!std::strcmp(argv[1],"--build-info")){std::printf("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"%s\",\"timing_repeats\":64,\"performance_assessed\":false}\n",operator_name);return 0;}
 if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;int fd=open(argv[2],O_CREAT|O_EXCL|O_WRONLY,0600);if(fd<0)return 2;gzFile out=gzdopen(fd,"wb1");if(!out){close(fd);return 2;}
 std::ofstream witness(std::string(argv[2])+".witness.jsonl");witness<<std::setprecision(17);
 bool passed=false,all_closed=true;unsigned cases=0,graphs=0,refusals=0,timings=0;Device weights;
 try{
#if LIE_IQ2_WIDTH_CONTROLLED_FIXTURE
  hipDeviceProp_t properties{};ck(hipGetDeviceProperties(&properties,0));
  need(!std::strncmp(properties.gcnArchName,"gfx1151",7)&&properties.warpSize==32,"Unexpected IQ2 qualification target");
#endif
  uint32_t seed=0x2a91375b;const size_t weightBytes=size_t(Experts)*M*RowBytes;
  std::vector<unsigned char>wg(weightBytes+2*G,0xa7),wu(weightBytes+2*G,0x53);
  for(auto*weights:{&wg,&wu})for(size_t off=G;off<G+weightBytes;off+=66){
   const uint16_t d=half_bits((word(seed)&1?-1.f:1.f)*std::ldexp(1.f+float(word(seed)&15)/16.f,-9-int(word(seed)%4)));std::memcpy(weights->data()+off,&d,2);
   for(unsigned q=0;q<8;++q){uint32_t indices=word(seed),signs=word(seed);std::memcpy(weights->data()+off+2+q*8,&indices,4);std::memcpy(weights->data()+off+6+q*8,&signs,4);}
  }
  auto*gate=weights.take<unsigned char>(wg.size());auto*up=weights.take<unsigned char>(wu.size());put(gate,wg);put(up,wu);
  std::vector<std::vector<unsigned>>patterns={{0,1},{15,16,17},{31,32,33},{63,64,65},{127,128,129},{1,129,3,64,0}};
  patterns.push_back(std::vector<unsigned>(Experts,40));std::vector<unsigned>skew(Experts);const unsigned bands[]={0,1,15,17,33,49,97};for(unsigned e=0;e<Experts;++e)skew[e]=bands[e%7];patterns.push_back(skew);
#if LIE_IQ2_WIDTH_CONTROLLED_FIXTURE
  // Timed descriptor domains must be selectable by the real mixed encoder.
  // Keep the original full-array sizes; numerical corner cases stay unchanged.
  if constexpr(TileRows==128){
   patterns[6].assign(Experts,0);std::fill_n(patterns[6].begin(),256,80);
   patterns[7].assign(Experts,0);std::fill_n(patterns[7].begin(),64,65);
   std::fill_n(patterns[7].begin()+64,64,97);std::fill_n(patterns[7].begin()+128,41,113);patterns[7][169]=475;
  }else{
   const unsigned tail_bands[]={0,1,15,33,49,57,57};
   for(unsigned e=0;e<Experts;++e)patterns[7][e]=tail_bands[e%7];
  }
#endif
  patterns.push_back({1,17,49});patterns.push_back({47,49});patterns.push_back({15,31});
  for(unsigned index=0;index<patterns.size();++index){
   const auto&counts=patterns[index];const unsigned slots=std::accumulate(counts.begin(),counts.end(),0u),offset=G+(index==9?2:0);
#if LIE_IQ2_WIDTH_CONTROLLED_FIXTURE
   if(index==6||index==7){
    need(slots==(index==6?20480u:15476u),"Wrong timed IQ2 distribution size");
    for(unsigned c:counts)need(TileRows==64?c<=64u:((c+63u)/64u)%2u==0,"Unselected timed IQ2 descriptor domain");
    std::printf("{\"distribution\":%u,\"tile_rows\":%u,\"counts\":[",index,TileRows);
    for(size_t e=0;e<counts.size();++e)std::printf("%s%u",e?",":"",counts[e]);std::puts("]}");
   }
#endif
   std::vector<int32_t>bounds(counts.size()+1),tiles,inputs,outputs,slot_expert(slots),slot_input(slots);unsigned cursor=0;
   for(unsigned e=0;e<counts.size();++e){const unsigned padded=index>=8?counts[e]:(counts[e]+15)/16*16;bounds[e+1]=bounds[e]+padded;
    for(unsigned t=0;t<padded;t+=TileRows)tiles.push_back(int32_t(e|(t/TileRows)<<16));
    for(unsigned t=0;t<padded;++t){int32_t dst=t<counts[e]?int32_t(slots-1-cursor++):-1;int32_t src=dst>=0?int32_t((unsigned(dst)*37+index*17)%XRows):-1;inputs.push_back(src);outputs.push_back(dst);if(dst>=0){slot_expert[dst]=e;slot_input[dst]=src;}}
   }
   need(cursor==slots&&!tiles.empty(),"Invalid fixture map");
   if(index>=8){std::printf("{\"descriptor\":true,\"pattern\":%u,\"case\":%u,\"bounds\":[",index,cases);for(size_t j=0;j<bounds.size();++j)std::printf("%s%d",j?",":"",bounds[j]);std::printf("],\"tiles\":[");for(size_t j=0;j<tiles.size();++j)std::printf("%s%d",j?",":"",tiles[j]);std::puts("]}");}
   Device d;ck(hipStreamCreate(&d.stream));bool attempted=false;
   try{
    std::vector<uint16_t>hx(size_t(XRows)*K+2*G,0x3555);for(size_t q=G;q<hx.size()-G;++q)hx[q]=half_bits(index==10?0.f:float(int(word(seed)%257)-128)/64.f);
    auto*x=d.take<uint16_t>(hx.size());put(x,hx);auto*dt=d.take<int32_t>(tiles.size());auto*db=d.take<int32_t>(bounds.size());auto*di=d.take<int32_t>(inputs.size());auto*dm=d.take<int32_t>(outputs.size());put(dt,tiles);put(db,bounds);put(di,inputs);put(dm,outputs);
    const size_t count=size_t(slots+13)*M+2*G+2;auto*a=d.take<uint32_t>(count);auto*b=d.take<uint32_t>(count);std::vector<uint32_t>poison(count,Poison);
    lie_qwen_routed_request request{LIE_QWEN_ROUTED_IQ2_PAIR,16,TileRows,uint32_t(tiles.size()),M,K,false};lie_qwen_routed_bindings ba{gate+G,up+G,x+G,nullptr,nullptr,dt,db,di,dm,a+offset,nullptr},bb=ba;bb.output=b+offset;
    auto blank=[&]{put(a,poison);put(b,poison);};auto launch=[&]{need(route(false,&request,&ba,d.stream),"Native refused");need(route(true,&request,&bb,d.stream),"Candidate refused");ck(hipGetLastError());};
    std::vector<uint32_t>canonical;
    auto verify=[&](bool graph,int archive_ref=-1){
     auto va=get(a,count),vb=get(b,count);need(va==vb,"IQ2 output differs");
     if(archive_ref>=0){
      need(va==canonical&&vb==canonical,"Timed complete arrays differ from retained reference");
      const uint64_t header[5]={cases,slots,offset,0,uint64_t(archive_ref)};bytes(out,header,sizeof(header));
     }else{
      pair(out,cases,slots,offset,va,vb);
      if(index==6||index==7)canonical=va;
     }
     double peak=0;
     for(size_t q=0;q<count;++q){if(q<offset||q>=offset+size_t(slots)*M)need(va[q]==Poison,"Inactive/guard write");else{float f=std::bit_cast<float>(va[q]);need(va[q]!=Poison&&std::isfinite(f),"Required F32 output unwritten/nonfinite");peak=std::max(peak,double(std::abs(f)));if(index==10)need((va[q]&0x7fffffffU)==0,"Nonzero zero-input output");}}
     double err=0,norm=0,maxerr=0;for(unsigned j=0;j<32;++j){unsigned slot=(j*9973u)%slots,row=(j*67u+13)%M;const auto*gw=wg.data()+G+(size_t(slot_expert[slot])*M+row)*RowBytes;const auto*uw=wu.data()+G+(size_t(slot_expert[slot])*M+row)*RowBytes;const auto*in=hx.data()+G+size_t(slot_input[slot])*K;double gd=0,ud=0;
      for(unsigned k=0;k<K;++k){double v=value(in[k]);gd+=double(decode(gw,k))*v;ud+=double(decode(uw,k))*v;}double expected=(gd*ud)/(1.0+std::exp(-gd));const uint32_t result=va[offset+size_t(slot)*M+row];const double error=double(std::bit_cast<float>(result))-expected;err+=error*error;norm+=expected*expected;maxerr=std::max(maxerr,std::abs(error));
      witness<<"{\"case\":"<<cases<<",\"slot\":"<<slot<<",\"row\":"<<row<<",\"offset\":"<<offset<<",\"output_bits\":"<<result<<",\"gate_weights\":[";for(unsigned q=0;q<RowBytes;++q){if(q)witness<<",";witness<<unsigned(gw[q]);}witness<<"],\"up_weights\":[";for(unsigned q=0;q<RowBytes;++q){if(q)witness<<",";witness<<unsigned(uw[q]);}witness<<"],\"input_bits\":[";for(unsigned q=0;q<K;++q){if(q)witness<<",";witness<<in[q];}witness<<"]}\n";
     }
     const double rms=std::sqrt(err/std::max(norm,1e-30)),rel=maxerr/std::max(peak,1e-30);need(rms<=.002&&rel<=.002,"Independent FP64 IQ2 oracle rejected");std::printf("{\"case\":%u,\"slots\":%u,\"offset\":%u,\"pattern\":%u,\"values\":%zu,\"archive_reference\":%d,\"graph\":%s,\"exact_bits\":true,\"required_stores\":true,\"guards\":true,\"fp64_samples\":32,\"fp64_relative_rms\":%.12g,\"fp64_relative_peak\":%.12g}\n",cases,slots,offset,index,count,archive_ref,graph?"true":"false",rms,rel);++cases;graphs+=graph;
    };
    const unsigned base_case=cases;blank();launch();ck(hipStreamSynchronize(d.stream));verify(false);
    if(index==8){ck(hipStreamBeginCapture(d.stream,hipStreamCaptureModeGlobal));launch();ck(hipStreamEndCapture(d.stream,&d.graph));
     size_t node_count=0;ck(hipGraphGetNodes(d.graph,nullptr,&node_count));need(node_count==2,"Graph does not contain exactly two kernels");std::vector<hipGraphNode_t>nodes(node_count);ck(hipGraphGetNodes(d.graph,nodes.data(),&node_count));void*functions[2]{};
#if defined(LIE_QWEN_IQ2_LIVE_EPILOGUE_DIAGNOSTIC) && LIE_QWEN_IQ2_LIVE_EPILOGUE_DIAGNOSTIC
     unsigned observed_arms=0;
#elif defined(LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC) && LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC
     unsigned observed_arms=0;
#endif
     for(size_t j=0;j<node_count;++j){hipGraphNodeType type;ck(hipGraphNodeGetType(nodes[j],&type));need(type==hipGraphNodeTypeKernel,"Unexpected graph node type");hipKernelNodeParams node{};ck(hipGraphKernelNodeGetParams(nodes[j],&node));need(node.func&&node.gridDim.x==10&&node.gridDim.y==tiles.size()&&node.gridDim.z==1&&node.blockDim.y==1&&node.blockDim.z==1,"Wrong graph kernel geometry");functions[j]=node.func;
#if defined(LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC) && LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC
      const char*name=hipKernelNameRefByPtr(node.func,d.stream);need(name,"Missing IQ2 graph symbol");
      const unsigned arm=!std::strcmp(name,LIE_IQ2_PAIRED_NATIVE_SYMBOL)?1:!std::strcmp(name,LIE_IQ2_PAIRED_CANDIDATE_SYMBOL)?2:0;
      need(arm&&!(observed_arms&arm),"Wrong or duplicate IQ2 paired-wave graph symbol");
      need(node.blockDim.x==(arm==1?256u:128u),"Wrong IQ2 paired-wave workgroup");observed_arms|=arm;
#else
      need(node.blockDim.x==256,"Wrong original IQ2 workgroup");
#endif
#if defined(LIE_QWEN_IQ2_LIVE_EPILOGUE_DIAGNOSTIC) && LIE_QWEN_IQ2_LIVE_EPILOGUE_DIAGNOSTIC
      const char*name=hipKernelNameRefByPtr(node.func,d.stream);need(name,"Missing IQ2 graph symbol");
      const unsigned arm=!std::strcmp(name,LIE_IQ2_LIVE_NATIVE_SYMBOL)?1:!std::strcmp(name,LIE_IQ2_LIVE_CANDIDATE_SYMBOL)?2:0;
      need(arm&&!(observed_arms&arm),"Wrong or duplicate IQ2 live epilogue graph symbol");observed_arms|=arm;
#endif
     }
#if defined(LIE_QWEN_IQ2_LIVE_EPILOGUE_DIAGNOSTIC) && LIE_QWEN_IQ2_LIVE_EPILOGUE_DIAGNOSTIC
     need(observed_arms==3,"Missing IQ2 live epilogue arm");
     std::printf("{\"binding\":\"iq2-live-epilogue-graph-v1\",\"tile_rows\":%u,\"native\":\"%s\",\"candidate\":\"%s\",\"grid\":[10,%zu,1],\"threads\":256}\n",TileRows,LIE_IQ2_LIVE_NATIVE_SYMBOL,LIE_IQ2_LIVE_CANDIDATE_SYMBOL,tiles.size());
#elif defined(LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC) && LIE_QWEN_IQ2_PAIRED_WAVE_DIAGNOSTIC
     need(observed_arms==3,"Missing IQ2 paired-wave arm");
     std::printf("{\"binding\":\"iq2-paired-wave-graph-v1\",\"tile_rows\":%u,\"native\":\"%s\",\"candidate\":\"%s\",\"grid\":[10,%zu,1],\"native_threads\":256,\"candidate_threads\":128}\n",TileRows,LIE_IQ2_PAIRED_NATIVE_SYMBOL,LIE_IQ2_PAIRED_CANDIDATE_SYMBOL,tiles.size());
#endif
     need(functions[0]!=functions[1],"Graph selected the same kernel in both arms");
     ck(hipGraphInstantiate(&d.replay,d.graph,nullptr,nullptr,0));for(unsigned q=0;q<3;++q){for(size_t k=G;k<hx.size()-G;++k)hx[k]=half_bits(float(int(word(seed)%129)-64)/32.f);put(x,hx);blank();ck(hipGraphLaunch(d.replay,d.stream));ck(hipStreamSynchronize(d.stream));verify(true);}}
    if(index==6||index==7){
     auto timed=[&](bool candidate){const auto*binding=candidate?&bb:&ba;ck(hipStreamSynchronize(d.stream));for(unsigned q=0;q<2;++q)need(route(candidate,&request,binding,d.stream),"Conditioning refused");ck(hipGetLastError());ck(hipStreamSynchronize(d.stream));auto begin=std::chrono::steady_clock::now();for(unsigned q=0;q<64;++q)need(route(candidate,&request,binding,d.stream),"Timed route refused");ck(hipGetLastError());ck(hipStreamSynchronize(d.stream));return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-begin).count()/64;};
     for(unsigned sample=0;sample<8;++sample){blank();double na,ca;if(sample&1){ca=timed(true);na=timed(false);}else{na=timed(false);ca=timed(true);}unsigned checked=cases;verify(false,int(base_case));++timings;std::printf("{\"timing\":true,\"pattern\":%u,\"sample\":%u,\"warmup\":%s,\"order\":\"%s\",\"native_ms\":%.12g,\"candidate_ms\":%.12g,\"repeats\":64,\"case\":%u,\"route\":\"eager_stream_sync_wall_conditioned2\",\"conditioning_calls\":2}\n",index,sample,sample<2?"true":"false",sample&1?"BA":"AB",na,ca,checked);}
    }
    need(get(x,hx.size())==hx&&get(dt,tiles.size())==tiles&&get(db,bounds.size())==bounds&&get(di,inputs.size())==inputs&&get(dm,outputs.size())==outputs,"Borrowed input/map mutated");
    blank();auto refuse=[&](lie_qwen_routed_request r,lie_qwen_routed_bindings b){need(!route(true,&r,&b,d.stream),"Invalid IQ2 diagnostic admitted");++refusals;};auto bad=request;bad.m--;refuse(bad,bb);bad=request;bad.k=2304;refuse(bad,bb);bad=request;bad.tile_rows=TileRows==128?64:128;refuse(bad,bb);bad=request;bad.packed=true;refuse(bad,bb);bad=request;bad.tiles=0;refuse(bad,bb);bad=request;bad.storage_type=10;refuse(bad,bb);auto missing=bb;missing.up=nullptr;refuse(request,missing);missing=bb;missing.weights=nullptr;refuse(request,missing);missing=bb;missing.input=nullptr;refuse(request,missing);missing=bb;missing.output=nullptr;refuse(request,missing);ck(hipStreamSynchronize(d.stream));need(get(b,count)==poison,"Refused call wrote output");
    attempted=true;all_closed=d.close()&&all_closed;need(all_closed,"Fixture retirement failed");
   }catch(...){if(!attempted)all_closed=d.close()&&all_closed;throw;}
  }
  need(get(gate,wg.size())==wg&&get(up,wu.size())==wu,"Encoded weights changed");witness.flush();need(bool(witness),"Witness write failed");passed=cases==30&&graphs==3&&refusals==110&&timings==16;
 }catch(const std::exception&e){std::fprintf(stderr,"%s fixture: %s\n",operator_name,e.what());}
 all_closed=weights.close()&&all_closed;const bool archive=gzclose(out)==Z_OK;std::printf("{\"complete\":%s,\"cases\":%u,\"graph_replays\":%u,\"refusals\":%u,\"closed\":%s,\"archive_closed\":%s,\"performance_assessed\":true}\n",passed?"true":"false",cases,graphs,refusals,all_closed?"true":"false",archive?"true":"false");return passed&&all_closed&&archive?0:1;
}
#endif
