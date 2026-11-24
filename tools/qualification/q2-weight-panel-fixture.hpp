// SPDX-License-Identifier: MIT
// Private complete original-byte pack/graph/cold-cost instrumentation.
#ifndef LIE_QUALIFY_Q2_WEIGHT_PANEL_FIXTURE_HPP
#define LIE_QUALIFY_Q2_WEIGHT_PANEL_FIXTURE_HPP
#include "q2-weight-panel-probe.h"
#include "q2-full-array-proof.hpp"
#include <array>
#include <filesystem>
#include <iomanip>
namespace q2_panel_fixture {
inline constexpr size_t Payload=size_t(Experts)*M*RowBytes;
inline unsigned char *source=nullptr,*mirror=nullptr;
inline void *pack_function=nullptr;
inline bool capture_pack=false,retirement_ok=true;
inline gzFile pack_archive=nullptr,cold_archive=nullptr;
inline FILE *meta=nullptr;
inline std::ofstream cold_witness;
inline unsigned cold_cases=0,cold_rounds=0;
inline gzFile open_archive(const char *path) {
 int fd=open(path,O_CREAT|O_EXCL|O_WRONLY,0600);need(fd>=0,"Panel archive exists/open failed");
 gzFile f=gzdopen(fd,"wb1");if(!f){close(fd);throw std::runtime_error("Panel gzip open failed");}return f;
}
inline void pack(hipStream_t stream) {
 need(lie_qualify_q2_weight_panel_pack(source,Payload,mirror,Payload,Experts,stream),"Panel pack refused");
}
inline void inspect_pack(hipGraphNode_t node,hipStream_t stream,const char *scope) {
 hipGraphNodeType type{};ck(hipGraphNodeGetType(node,&type));need(type==hipGraphNodeTypeKernel,"Panel pack is not kernel");
 hipKernelNodeParams p{};ck(hipGraphKernelNodeGetParams(node,&p));
 const char *name=hipKernelNameRefByPtr(p.func,stream);
 need(name&&std::strstr(name,"Q2WeightPanelPackKernel"),"Wrong pack graph function");
 need(p.gridDim.x==Experts*20&&p.gridDim.y==1&&p.gridDim.z==1&&p.blockDim.x==256&&p.blockDim.y==1&&p.blockDim.z==1&&p.sharedMemBytes==0&&p.kernelParams,"Wrong pack geometry");
 if(!pack_function)pack_function=p.func;need(pack_function==p.func,"Pack function changed");
 const std::array<uintptr_t,2> expected{(uintptr_t)source,(uintptr_t)mirror};std::array<uintptr_t,2> actual{};
 for(unsigned i=0;i<2;++i){need(p.kernelParams[i],"Missing pack argument");std::memcpy(&actual[i],p.kernelParams[i],8);need(actual[i]==expected[i],"Wrong pack argument");}
 std::fprintf(meta,"{\"pack_binding\":\"%s\",\"symbol\":\"%s\",\"grid\":[%u,1,1],\"block\":[256,1,1],\"dynamic_lds\":0,\"actual\":[%llu,%llu],\"expected\":[%llu,%llu]}\n",scope,name,Experts*20,(unsigned long long)actual[0],(unsigned long long)actual[1],(unsigned long long)expected[0],(unsigned long long)expected[1]);
}
inline void graph_dependencies(hipGraph_t graph,hipGraphNode_t native,hipGraphNode_t prepare,hipGraphNode_t consumer) {
 need(native&&prepare&&consumer&&native!=prepare&&prepare!=consumer&&native!=consumer,"Missing/aliased panel graph nodes");
 size_t n=0;ck(hipGraphGetEdges(graph,nullptr,nullptr,&n));need(n==2,"Panel graph edge count differs");
 std::array<hipGraphNode_t,2> a{},b{};ck(hipGraphGetEdges(graph,a.data(),b.data(),&n));unsigned mask=0;
 for(unsigned i=0;i<2;++i){if(a[i]==native&&b[i]==prepare)mask|=1;else if(a[i]==prepare&&b[i]==consumer)mask|=2;else need(false,"Wrong panel producer-consumer edge");}need(mask==3,"Missing panel dependency");
 std::fprintf(meta,"{\"matrix_dependencies\":true,\"nodes\":3,\"edges\":[[\"native\",\"pack\"],[\"pack\",\"candidate\"]]}\n");
}
inline void setup(Device &weights,unsigned char *dw,const std::vector<unsigned char>& hw) {
 need(hw.size()==Payload+2*G,"Wrong source weight allocation");
 pack_archive=open_archive("packed-weights.bin.gz");cold_archive=open_archive("cold-arrays.bin.gz");
 int fd=open("panel-proof.jsonl",O_CREAT|O_EXCL|O_WRONLY,0600);need(fd>=0,"Panel proof open failed");meta=fdopen(fd,"w");if(!meta){close(fd);throw std::runtime_error("Panel proof stream failed");}
 need(!std::filesystem::exists("cold-arrays.bin.gz.witness.jsonl"),"Cold witness exists");
 cold_witness.open("cold-arrays.bin.gz.witness.jsonl");cold_witness<<std::setprecision(17);need(bool(cold_witness),"Cold witness open failed");
 auto *base=weights.take<unsigned char>(hw.size());source=dw+G;mirror=base+G;ck(hipMemset(base,0x5a,hw.size()));
 std::fprintf(meta,"{\"weight_view\":true,\"source\":%llu,\"mirror\":%llu,\"payload_bytes\":%zu,\"guard_bytes\":%u,\"source_base\":%llu,\"mirror_base\":%llu}\n",(unsigned long long)(uintptr_t)source,(unsigned long long)(uintptr_t)mirror,Payload,G,(unsigned long long)(uintptr_t)dw,(unsigned long long)(uintptr_t)base);
 bytes(pack_archive,"LIEQ2WP1",8);const uint64_t records=3;bytes(pack_archive,&records,8);
 Device d;bool attempted=false;
 try {
  ck(hipStreamCreate(&d.stream));ck(hipStreamBeginCapture(d.stream,hipStreamCaptureModeGlobal));pack(d.stream);ck(hipStreamEndCapture(d.stream,&d.graph));
  size_t n=0;ck(hipGraphGetNodes(d.graph,nullptr,&n));need(n==1,"Pack-only graph count differs");hipGraphNode_t node{};ck(hipGraphGetNodes(d.graph,&node,&n));inspect_pack(node,d.stream,"setup");
  size_t edges=0;ck(hipGraphGetEdges(d.graph,nullptr,nullptr,&edges));need(edges==0,"Unexpected pack-only dependency");
  ck(hipGraphInstantiate(&d.replay,d.graph,nullptr,nullptr,0));
  std::vector<unsigned char> active=hw,final_mirror;
  for(unsigned trial=0;trial<3;++trial) {
   active=hw;if(trial==1){active[G+7*RowBytes+16]^=1;active[G+(M-1)*RowBytes+2*84+48]^=1;}
   put(dw,active);ck(hipGraphLaunch(d.replay,d.stream));ck(hipStreamSynchronize(d.stream));
   auto raw=get(dw,hw.size()),packed=get(base,hw.size());need(raw==active,"Pack mutated original source");
   for(unsigned j=0;j<G;++j)need(packed[j]==0x5a&&packed[packed.size()-1-j]==0x5a,"Pack guard write");
   for(size_t i=0;i<Payload/4;++i)need(!std::memcmp(raw.data()+G+i*4,packed.data()+G+lie_q2_weight_panel_word(i)*4,4),"Full packed word mismatch");
   const uint64_t header[3]={trial,raw.size(),packed.size()};bytes(pack_archive,header,sizeof(header));bytes(pack_archive,raw.data(),raw.size());bytes(pack_archive,packed.data(),packed.size());
   std::fprintf(meta,"{\"pack_replay\":%u,\"source_unchanged\":true,\"full_integer_equal\":true,\"guards\":true,\"payload_bytes\":%zu}\n",trial,Payload);
   if(trial==2)final_mirror=std::move(packed);
  }
  // Refuse invalid views before enqueue; retain the complete mirror afterward.
  unsigned refused=0;
  auto reject=[&](const void*s,size_t sb,void*p,size_t pb,unsigned e){need(!lie_qualify_q2_weight_panel_pack(s,sb,p,pb,e,d.stream),"Invalid pack view accepted");++refused;};
  reject(source,Payload-1,mirror,Payload,Experts);reject(source,Payload,mirror,Payload-1,Experts);
  reject(source,Payload,source,Payload,Experts);reject(nullptr,Payload,mirror,Payload,Experts);
  reject(source,Payload,mirror,Payload,0);reject(source,Payload,mirror,Payload,Experts+1);
  ck(hipStreamSynchronize(d.stream));need(get(dw,hw.size())==hw&&get(base,hw.size())==final_mirror,"Refused pack changed storage");
  std::fprintf(meta,"{\"pack_refusals\":%u,\"source_and_mirror_unchanged\":true}\n",refused);
  attempted=true;const bool ok=d.close();retirement_ok=retirement_ok&&ok;need(ok,"Pack graph retirement failed");
 }catch(...){if(!attempted)retirement_ok=d.close()&&retirement_ok;throw;}
}
template<class Native,class Panel,class Verify,class Blank>
inline void cold_timings(unsigned pattern,hipStream_t stream,Native native,Panel panel,Verify verify,Blank blank) {
 auto timed=[&](bool with_consumer){
  ck(hipStreamSynchronize(stream));for(unsigned i=0;i<kConditioningCalls;++i){pack(stream);if(with_consumer)panel();}ck(hipStreamSynchronize(stream));
  const auto start=std::chrono::steady_clock::now();for(unsigned i=0;i<kTimingRepeats;++i){pack(stream);if(with_consumer)panel();}ck(hipStreamSynchronize(stream));
  return std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()/kTimingRepeats;
 };
 for(unsigned sample=0;sample<8;++sample){blank();double a,b;if(sample&1){b=timed(true);a=native();}else{a=native();b=timed(true);}
  verify(cold_cases++);++cold_rounds;
  double prepare=timed(false);
  std::fprintf(meta,"{\"cold_timing\":true,\"pattern\":%u,\"sample\":%u,\"warmup\":%s,\"order\":\"%s\",\"case\":%u,\"native_ms\":%.12g,\"cold_ms\":%.12g,\"pack_ms\":%.12g,\"repeats\":%u,\"conditioning_calls\":%u}\n",pattern,sample,sample<2?"true":"false",sample&1?"BA":"AB",cold_cases-1,a,b,prepare,kTimingRepeats,kConditioningCalls);
 }
}
inline bool close() {
 bool ok=retirement_ok;
 if(pack_archive){ok=(gzclose(pack_archive)==Z_OK)&&ok;pack_archive=nullptr;}
 if(cold_archive){ok=(gzclose(cold_archive)==Z_OK)&&ok;cold_archive=nullptr;}
 if(cold_witness.is_open()){cold_witness.flush();ok=bool(cold_witness)&&ok;cold_witness.close();ok=!cold_witness.fail()&&ok;}
 if(meta){ok=(!std::ferror(meta))&&ok;ok=(std::fclose(meta)==0)&&ok;meta=nullptr;}
 return ok&&cold_cases==16&&cold_rounds==16;
}
} // namespace q2_panel_fixture
#endif
