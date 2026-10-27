// SPDX-License-Identifier: MIT
// Same qualified numerical objects; calibrate first-arm behavior, not model PP/TG.
#include "lie/hip_qwen_matrix.h"
#include "hc-calibration-policy.h"
#include "hc-fixture-resources.hpp"
#include "hc-down-fixed-surface-graph.h"
#include "hc-down-graph-inspect.hpp"
extern "C" {
#include "artifact_sha256.h"
}
#include <zlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <array>
#include <chrono>
#include <cstdio>
#include <string>
#include <thread>

namespace {
constexpr unsigned G=16,K=10240,M=320,N=2048,MaxN=2049;
constexpr const char *Native="_ZN3lie8qwen_hip7hc_down12_GLOBAL__N_120HcDownSiluHalfKernelILi64ELi32ELi16ELi16ELi256ELi1EEEvPKtS5_PfiiiiiP6__halff";
constexpr const char *Private="_ZN3lie8qwen_hip7hc_down12_GLOBAL__N_124HcDownFixedSurfaceKernelEPKtS4_PfP6__half";
template<class T>std::string digest(const std::vector<T>&v) {
 lie_artifact_sha256 s;char out[65];lie_artifact_sha256_init(&s);
 lie_artifact_sha256_update(&s,v.data(),v.size()*sizeof(T));lie_artifact_sha256_finish(&s,out);return out;
}
bool same_node(const lie_qwen_hc_down_chain_bindings*b,void*const*args,size_t count,
 const uint32_t grid[3],const uint32_t block[3],size_t lds,unsigned arm) {
 return arm<2&&lie_hc_fixed_graph_node(b,args,count,grid,block,lds,0);
}
void bytes(gzFile f,const void*p,size_t n){require(gzwrite(f,p,unsigned(n))==int(n),"Calibration archive write failed");}
template<class T>void bytes(gzFile f,const std::vector<T>&v){bytes(f,v.data(),v.size()*sizeof(T));}
struct Bank {
 std::vector<uint16_t>w,x,reference_half;
 std::vector<float>reference;
 uint16_t *dw=nullptr,*dx=nullptr,*ha=nullptr,*hb=nullptr;
 float *a=nullptr,*b=nullptr;
};
lie_qwen_hc_down_chain_bindings binding(Bank&b,unsigned output) {
 return {b.dw+G,b.dx+G,(output?b.b:b.a)+G,(output?b.hb:b.ha)+G,
  size_t(M)*K*2,size_t(N)*K*2,size_t(N)*M*4,size_t(N)*M*2,N,M,K,4};
}
void launch(Bank&b,unsigned output,bool private_entry,hipStream_t stream) {
 const auto p=binding(b,output);
 require(private_entry?lie_hip_qwen_hc_down_fixed_surface(&p,stream)
                      :lie_hip_qwen_hc_down_silu_half(&p,stream),"Calibration operator refused");
}
using Clock=std::chrono::steady_clock;
uint64_t ns(Clock::duration t){return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(t).count());}
}

int main(int argc,char**argv) {
 if(argc==2&&!std::strcmp(argv[1],"--build-info")) {
  std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"hc-order-calibration\",\"epochs\":14,\"cells\":4,\"warmup_epochs\":2,\"banks\":3,\"timed_graph_replays\":16,\"prewarm_graph_replays\":64,\"idle_ms\":500}");return 0;
 }
 if(argc!=3||std::strcmp(argv[1],"--calibrate"))return 2;
 const int fd=open(argv[2],O_CREAT|O_EXCL|O_WRONLY,0600);if(fd<0)return 2;
 gzFile archive=gzdopen(fd,"wb1");if(!archive){close(fd);return 2;}
 Owned own;bool complete=false;
 try {
  hipDeviceProp_t device{};check(hipGetDeviceProperties(&device,0));
  require(!std::strncmp(device.gcnArchName,"gfx1151",7)&&device.warpSize==32,"Unexpected calibration target");
  check(hipStreamCreateWithFlags(&own.stream,hipStreamNonBlocking));
  const size_t count=size_t(MaxN)*M+2*G;
  const std::vector<float>blank(count,-83.125f);const std::vector<uint16_t>half_blank(count,0x7e55);
  std::array<Bank,3>banks;
  for(unsigned i=0;i<3;++i) {
   auto&b=banks[i];b.w.resize(size_t(M)*K+2*G);b.x.resize(size_t(N)*K+2*G);
   require(lie_hc_calibration_fill(b.w.data(),b.w.size(),b.x.data(),b.x.size(),i),"Calibration input policy refused");
   b.dw=own.take<uint16_t>(b.w.size());b.dx=own.take<uint16_t>(b.x.size());
   b.a=own.take<float>(count);b.b=own.take<float>(count);b.ha=own.take<uint16_t>(count);b.hb=own.take<uint16_t>(count);
   put(b.dw,b.w);put(b.dx,b.x);put(b.a,blank);put(b.b,blank);put(b.ha,half_blank);put(b.hb,half_blank);
   launch(b,0,false,own.stream);launch(b,1,true,own.stream);check(hipStreamSynchronize(own.stream));
   b.reference=get(b.a,count);b.reference_half=get(b.ha,count);
   require(equal(b.reference,get(b.b,count))&&b.reference_half==get(b.hb,count),"Calibration reference differs");
   std::printf("{\"calibration_bank\":%u,\"rows\":2048,\"weight_words\":%zu,\"input_words\":%zu,\"output_words\":%zu,\"weights_sha256\":\"%s\",\"input_sha256\":\"%s\",\"reference_f32_sha256\":\"%s\",\"reference_half_sha256\":\"%s\"}\n",i,b.w.size(),b.x.size(),count,digest(b.w).c_str(),digest(b.x).c_str(),digest(b.reference).c_str(),digest(b.reference_half).c_str());
  }
  const HcGraphProtocol aa={{Native,Native},{10,10},same_node};
  const HcGraphProtocol ab={{Native,Private},{10,4},lie_hc_fixed_graph_node};
  const char*labels[]={"calibration-A","calibration-B-native","calibration-B-private"};
  std::array<hipGraphExec_t,3>chains;
  for(unsigned which=0;which<3;++which) {
   const unsigned output=which?1:0;const bool private_entry=which==2;
   hipGraph_t graph=nullptr;check(hipStreamBeginCapture(own.stream,hipStreamCaptureModeThreadLocal));
   for(auto&b:banks)launch(b,output,private_entry,own.stream);
   check(hipStreamEndCapture(own.stream,&graph));own.graphs.push_back(graph);
   std::vector<lie_qwen_hc_down_chain_bindings>bindings;
   for(auto&b:banks)bindings.push_back(binding(b,output));
   hc_graph_check(graph,own.stream,labels[which],bindings,private_entry?ab:aa,int(output),
    private_entry?LIE_HC_GRAPH_DISTINCT_VARIANTS:LIE_HC_GRAPH_IDENTICAL_CONTROL);
   hipGraphExec_t exec=nullptr;check(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));own.execs.push_back(exec);chains[which]=exec;
  }
  hipEvent_t begin=nullptr,end=nullptr;check(hipEventCreate(&begin));check(hipEventCreate(&end));own.events.push_back(begin);own.events.push_back(end);
  for(unsigned epoch=0;epoch<14;++epoch)for(unsigned slot=0;slot<4;++slot) {
   lie_hc_calibration_case p;require(lie_hc_calibration_case_make(epoch,slot,&p),"Calibration schedule refused");
   const auto idle=Clock::now();std::this_thread::sleep_for(std::chrono::milliseconds(p.idle_ms));const auto idle_ns=ns(Clock::now()-idle);
   float ms[2]{};unsigned warmed[2]{};
   for(unsigned order=0;order<2;++order) {
    const unsigned role=(p.first+order)%2;const auto chain=chains[role?(p.private_candidate?2:1):0];
    for(unsigned repeat=0;repeat<p.prewarm_graph_replays;++repeat){check(hipGraphLaunch(chain,own.stream));++warmed[role];}
    check(hipStreamSynchronize(own.stream));
    check(hipEventRecord(begin,own.stream));
    for(unsigned repeat=0;repeat<p.timed_graph_replays;++repeat)check(hipGraphLaunch(chain,own.stream));
    check(hipEventRecord(end,own.stream));check(hipEventSynchronize(end));check(hipEventElapsedTime(&ms[role],begin,end));
   }
   for(unsigned i=0;i<3;++i) {
    auto&b=banks[i];auto a=get(b.a,count),c=get(b.b,count);auto ah=get(b.ha,count),ch=get(b.hb,count);
    require(equal(b.reference,a)&&equal(b.reference,c)&&ah==b.reference_half&&ch==b.reference_half,"Timed complete outputs differ");
    std::printf("{\"calibration_output\":true,\"epoch\":%u,\"cell\":%u,\"bank\":%u,\"a_f32_sha256\":\"%s\",\"b_f32_sha256\":\"%s\",\"a_half_sha256\":\"%s\",\"b_half_sha256\":\"%s\"}\n",epoch,p.cell,i,digest(a).c_str(),digest(c).c_str(),digest(ah).c_str(),digest(ch).c_str());
   }
   std::printf("{\"calibration_round\":true,\"epoch\":%u,\"slot\":%u,\"cell\":%u,\"first\":%u,\"warmup\":%s,\"private_candidate\":%s,\"idle_ns\":%llu,\"timed_graph_replays\":%u,\"calls\":48,\"prewarm_a\":%u,\"prewarm_b\":%u,\"a_ms\":%.9g,\"b_ms\":%.9g}\n",epoch,slot,p.cell,p.first,p.warmup?"true":"false",p.private_candidate?"true":"false",(unsigned long long)idle_ns,p.timed_graph_replays,warmed[0],warmed[1],ms[0],ms[1]);std::fflush(stdout);
  }
  bytes(archive,"LIEHCT01",8);
  for(unsigned i=0;i<3;++i) {
   auto&b=banks[i];require(unchanged(b.dw,b.w)&&unchanged(b.dx,b.x),"Calibration immutable input changed");
   const uint64_t header[]={i,N,count,count,G,6,0,1};bytes(archive,header,sizeof(header));
   bytes(archive,b.reference);bytes(archive,b.reference_half);
   bytes(archive,get(b.a,count));bytes(archive,get(b.ha,count));bytes(archive,get(b.b,count));bytes(archive,get(b.hb,count));
   std::printf("{\"calibration_inputs_unchanged\":%u,\"checked_bytes\":%zu}\n",i,(b.w.size()+b.x.size())*2);
  }
  complete=true;
 }catch(const std::exception&e){std::fprintf(stderr,"HC order calibration: %s\n",e.what());}
 const bool archive_ok=gzclose(archive)==Z_OK;const bool closed=own.close();
 std::printf("{\"passed\":%s,\"synthetic\":true,\"model_inference\":false,\"cleanup_ok\":%s}\n",complete&&archive_ok&&closed?"true":"false",closed?"true":"false");
 return complete&&archive_ok&&closed?0:1;
}
