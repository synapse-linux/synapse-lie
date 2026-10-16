// SPDX-License-Identifier: MIT
#include "lie/hip_qwen_vector.h"
#include "fixture_resources.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/mmq/qfn_mmq.h"
#include <hip/hip_fp16.h>
#include <cstring>
#include <string>
#include <vector>
using namespace lie::hip_fixture;
extern "C" void lie_fixture_original_q8_1(const float*,void*,const lie_qwen_q8_1_view*,void*);
struct Shape{unsigned n,m,k;bool gated;};
static void run(Shape s,const lie_qwen_q8_1_view* generic,unsigned pattern,bool graph,unsigned index) {
  lie_qwen_q8_1_plan stage{};lie_qwen_vector_plan plan{};
  if(generic){if(!lie_qwen_q8_1_plan_make(generic,&stage))throw std::runtime_error("generic plan refused");}
  else if(!lie_qwen_q8_1_contiguous(s.n,s.k,&stage)||!lie_qwen_vector_plan_make(s.n,s.m,s.k,s.gated,&plan)||stage.bytes!=qfn_mmq_q8_1_bytes(s.n,s.k))throw std::runtime_error("vector plan differs");
  const auto& v=stage.view;
  const std::size_t inputs=(v.groups-1)*v.stride_group+(v.planes-1)*v.stride_plane+(v.rows-1)*v.stride_row+v.columns;
  const std::size_t weight_bytes=generic?34:std::size_t(s.m)*s.k/32*34;
  const std::size_t output_bytes=generic?0:std::size_t(s.n)*s.m*4;
  Buffer x(inputs*4),w(weight_bytes),g(weight_bytes),a(stage.bytes+32),b(stage.bytes+32),y(output_bytes+32),z(output_bytes+32);Stream stream;
  std::uint32_t seed=0x73984152u;
  auto random=[&]{seed=seed*1664525u+1013904223u;return seed;};
  auto fill=[&](unsigned pass){
    std::vector<float> values(inputs);const float ties[]={-127,127,-1.5f,1.5f,-0.5f,0.5f,0,-0.0f,1e-6f,-1e-6f};
    for(std::size_t i=0;i<inputs;++i)values[i]=pattern==0?0.0f:pattern==1?float(int((random()>>16)&2047u)-1024)/128.0f:ties[(i+pass)%10];
    check(hipMemcpy(x.data,values.data(),inputs*4,hipMemcpyHostToDevice));
    for(auto* buffer:{&w,&g}){
      std::vector<std::uint8_t> weights(weight_bytes);
      for(std::size_t offset=0;offset<weight_bytes;offset+=34){__half scale=__float2half(float((random()%31)+1)/4096.0f);std::memcpy(weights.data()+offset,&scale,2);for(unsigned j=2;j<34;++j)weights[offset+j]=std::uint8_t(random()>>24);}
      check(hipMemcpy(buffer->data,weights.data(),weights.size(),hipMemcpyHostToDevice));
    }
    for(auto* buffer:{&a,&b})check(hipMemset(buffer->data,0xa5,stage.bytes+32));
    for(auto* buffer:{&y,&z})check(hipMemset(buffer->data,0xa5,output_bytes+32));
  };
  auto launch=[&]{
    if(generic){lie_fixture_original_q8_1(static_cast<const float*>(x.data),a.data,&v,stream.value);if(!lie_hip_qwen_quantize_q8_1_enqueue(static_cast<const float*>(x.data),b.data,&v,stream.value))throw std::runtime_error("generic owned enqueue refused");check(hipGetLastError());}
    else {
      if(qfn_mmq_quantize_q8_1(static_cast<const float*>(x.data),a.data,s.n,s.k,stream.value)||lie_hip_qwen_quantize_q8_1(static_cast<const float*>(x.data),b.data,s.n,s.k,stream.value))throw std::runtime_error("Q8_1 enqueue refused");
      if(qfn_mmq_q8_0_dense_vec_preq(w.data,s.gated?g.data:nullptr,a.data,static_cast<float*>(y.data),s.m,s.n,s.k,stream.value)||lie_hip_qwen_q8_vector(w.data,s.gated?g.data:nullptr,b.data,static_cast<float*>(z.data),s.m,s.n,s.k,stream.value))throw std::runtime_error("vector enqueue refused");
    }
  };
  auto compare=[&](unsigned pass){
    std::size_t mismatch=0;bool guard=true;
    auto same=[&](Buffer& lhs,Buffer& rhs,std::size_t count){std::vector<std::uint8_t> aa(count+32),bb(count+32);check(hipMemcpy(aa.data(),lhs.data,aa.size(),hipMemcpyDeviceToHost));check(hipMemcpy(bb.data(),rhs.data,bb.size(),hipMemcpyDeviceToHost));for(std::size_t i=0;i<count;++i)mismatch+=aa[i]!=bb[i];for(std::size_t i=count;i<count+32;++i)guard&=aa[i]==0xa5&&bb[i]==0xa5;};
    same(a,b,stage.bytes);if(!generic)same(y,z,output_bytes);
    std::printf("{\"case\":%u,\"pass\":%u,\"generic\":%s,\"rows\":%u,\"m\":%u,\"k\":%u,\"gated\":%s,\"pattern\":%u,\"graph\":%s,\"route\":%u,\"bytes\":%zu,\"mismatched_bytes\":%zu,\"tail_guard\":%s}\n",index,pass,generic?"true":"false",s.n,s.m,s.k,s.gated?"true":"false",pattern,graph?"true":"false",generic?99u:unsigned(plan.route),stage.bytes+output_bytes,mismatch,guard?"true":"false");std::fflush(stdout);if(mismatch||!guard)throw std::runtime_error("Q8 vector/stage parity differs");
  };
  fill(0);
  if(graph){Graph capture;check(hipStreamBeginCapture(stream.value,hipStreamCaptureModeThreadLocal));launch();check(hipStreamEndCapture(stream.value,&capture.value));check(hipGraphInstantiate(&capture.exec,capture.value,nullptr,nullptr,0));check(hipGraphLaunch(capture.exec,stream.value));check(hipStreamSynchronize(stream.value));compare(0);fill(1);check(hipGraphLaunch(capture.exec,stream.value));check(hipStreamSynchronize(stream.value));compare(1);}
  else{launch();check(hipStreamSynchronize(stream.value));compare(0);}
}
int main(int argc,char** argv) {
  if(lie_hip_qwen_q8_vector(nullptr,nullptr,nullptr,nullptr,65,1,32,nullptr)!=-1||lie_hip_qwen_quantize_q8_1(nullptr,nullptr,1,32,nullptr)!=-1)return 1;
  if(argc==2&&!std::strcmp(argv[1],"--build-info")){std::puts("{\"fixture\":\"qwen-q8-vector-v1\",\"target\":\"gfx1151\",\"cases\":252,\"reports\":378,\"performance\":false}");return 0;}
  if(argc!=1)return 2;
  try{
    hipDeviceProp_t prop{};check(hipGetDeviceProperties(&prop,0));if(std::string(prop.gcnArchName).find("gfx1151")!=0||prop.warpSize!=32)throw std::runtime_error("requires gfx1151 wave32");
    std::vector<Shape> shapes;for(unsigned n=1;n<=8;++n)for(bool gate:{false,true})shapes.push_back({n,65,320,gate});
    for(unsigned n:{1,3,8,12,16,24,40,56})shapes.push_back({n,320,10240,false});
    for(unsigned n:{9,16,17,24,25,32})shapes.push_back({n,65,320,false});
    for(unsigned n:{9,16,17,32})shapes.push_back({n,2561,2560,false});
    for(unsigned n:{33,48})shapes.push_back({n,8193,2560,false});
    const lie_qwen_q8_1_view views[]={{32,512,32,32,32,1,1,1},{320,512,320,5440,5440,17,1,1},{1056,1536,1056,136224,136224,129,1,1},{320,512,320,320,4160,1,13,1},{64,512,68,208,1048,3,5,2},{512,512,512,1536,6144,3,4,3}};
    unsigned count=0;for(auto s:shapes)for(unsigned pattern=0;pattern<3;++pattern)for(bool graph:{false,true})run(s,nullptr,pattern,graph,++count);
    for(auto& v:views)for(unsigned pattern=0;pattern<3;++pattern)for(bool graph:{false,true})run({v.rows*v.planes*v.groups,0,unsigned(v.columns),false},&v,pattern,graph,++count);
    if(count!=252||cleanup_failed)throw std::runtime_error("inventory/cleanup differs");std::printf("{\"passed\":true,\"cases\":%u,\"performance\":false}\n",count);return 0;
  }catch(const std::exception& e){std::fprintf(stderr,"Fixture failed: %s\n",e.what());return 1;}
}
