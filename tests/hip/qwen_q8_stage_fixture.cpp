// SPDX-License-Identifier: MIT
// Original selected GPU encoding versus owned encoding; no throughput claim.
#include "lie/qwen_stage.h"
#include "lie/hip_qwen_q8_stage.h"
#include "fixture_resources.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include <cstring>
#include <string>
#include <vector>
namespace original=gufo::models::qwen38_flash_next::rocm;
using namespace lie::hip_fixture;
static void run(unsigned op,std::size_t rows,std::size_t k,unsigned pattern,
                bool capture,unsigned index) {
  lie_qwen_q8_stage_plan plan{};
  if(!lie_qwen_q8_stage_plan_make(rows,k,&plan)||plan.bytes!=original::Q8TiledBytes(rows,k))
    throw std::runtime_error("Q8 allocation policy differs");
  const auto count=rows*k;
  std::vector<float> x(count),up(count);
  const float ties[]={-127,127,-1.5f,1.5f,-0.5f,0.5f,-0.0f,0,1e-6f,-1e-6f};
  std::uint32_t seed=0x51863729u;
  Buffer dx(count*4),du(count*4),dr(plan.bytes+32),dc(plan.bytes+32);
  Stream stream;
  auto inputs=[&](unsigned pass){
    for(std::size_t i=0;i<count;++i){
      seed=seed*1664525u+1013904223u;
      const float value=static_cast<float>(int((seed>>16)&2047u)-1024)/128.0f;
      x[i]=pattern==0?0.0f:pattern==1?value:ties[(i+pass)%10];
      up[i]=pattern==0?0.0f:pattern==1?value/4.0f:ties[(i+pass+2)%10];
    }
    check(hipMemcpy(dx.data,x.data(),count*4,hipMemcpyHostToDevice));
    check(hipMemcpy(du.data,up.data(),count*4,hipMemcpyHostToDevice));
    check(hipMemset(dr.data,0xa5,plan.bytes+32));check(hipMemset(dc.data,0xa5,plan.bytes+32));
  };
  auto launch=[&]{
    const auto* input=static_cast<const float*>(dx.data);
    const auto* other=static_cast<const float*>(du.data);
    bool accepted;
    if(op==0){
      original::QuantizeQ8Tiled(input,dr.data,rows,k,stream.value);
      accepted=lie_hip_qwen_quantize_q8_tiled(input,dc.data,rows,k,stream.value);
    }else{
      if(!original::SwigluQ8Tiled(input,other,dr.data,rows,k,stream.value))
        throw std::runtime_error("original SwiGLU binding refused");
      accepted=lie_hip_qwen_swiglu_q8_tiled(input,other,dc.data,rows,k,stream.value);
    }
    if(!accepted)throw std::runtime_error("owned Q8 binding refused");
  };
  inputs(0);
  if(capture){
    Graph graph;
    check(hipStreamBeginCapture(stream.value,hipStreamCaptureModeThreadLocal));
    launch();check(hipStreamEndCapture(stream.value,&graph.value));
    check(hipGraphInstantiate(&graph.exec,graph.value,nullptr,nullptr,0));
    check(hipGraphLaunch(graph.exec,stream.value));check(hipStreamSynchronize(stream.value));
    inputs(1);
    check(hipGraphLaunch(graph.exec,stream.value));check(hipStreamSynchronize(stream.value));
  }else{launch();check(hipGetLastError());check(hipStreamSynchronize(stream.value));}
  std::vector<std::uint8_t> a(plan.bytes+32),b(plan.bytes+32);
  check(hipMemcpy(a.data(),dr.data,a.size(),hipMemcpyDeviceToHost));
  check(hipMemcpy(b.data(),dc.data,b.size(),hipMemcpyDeviceToHost));
  std::size_t mismatch=0;bool guard=true;
  for(std::size_t i=0;i<plan.bytes;++i)mismatch+=a[i]!=b[i];
  for(std::size_t i=plan.bytes;i<plan.bytes+32;++i)guard&=a[i]==0xa5&&b[i]==0xa5;
  std::printf("{\"case\":%u,\"operation\":%u,\"rows\":%zu,\"k\":%zu,\"pattern\":%u,\"graph\":%s,\"vector4\":%s,\"bytes\":%zu,\"mismatched_bytes\":%zu,\"tail_guard\":%s}\n",
      index,op,rows,k,pattern,capture?"true":"false",plan.vector4?"true":"false",plan.bytes,mismatch,guard?"true":"false");
  std::fflush(stdout);
  if(mismatch||!guard)throw std::runtime_error("Q8 encoding or tail parity failed");
}
int main(int argc,char** argv){
  if(lie_hip_qwen_quantize_q8_tiled(nullptr,nullptr,1,32,nullptr)||
     lie_hip_qwen_swiglu_q8_tiled(nullptr,nullptr,nullptr,1,32,nullptr)){
    std::fputs("Invalid Q8 host binding accepted\n",stderr);return 1;
  }
  if(argc==2&&!std::strcmp(argv[1],"--build-info")){
    std::puts("{\"fixture\":\"qwen-q8-stage-extraction-v1\",\"target\":\"gfx1151\",\"cases\":168,\"performance\":false}");return 0;
  }
  if(argc!=1){std::fputs("Unsupported argument\n",stderr);return 2;}
  try{
    hipDeviceProp_t prop{};check(hipGetDeviceProperties(&prop,0));
    if(std::string(prop.gcnArchName).find("gfx1151")!=0||prop.warpSize!=32)
      throw std::runtime_error("fixture requires gfx1151 wave32");
    std::puts("{\"device\":\"gfx1151\",\"wave_size\":32}");
    const std::size_t shapes[][2]={{1,32},{1,64},{3,32},{15,320},{16,320},{17,320},
        {6,640},{7,640},{127,32},{128,32},{129,32},{31,2560},{2048,2560},{33,6144}};
    unsigned count=0;
    for(unsigned op=0;op<2;++op)for(auto& shape:shapes)
      for(unsigned pattern=0;pattern<3;++pattern)for(bool graph:{false,true})
        run(op,shape[0],shape[1],pattern,graph,++count);
    if(count!=168||cleanup_failed)throw std::runtime_error("case inventory or cleanup failed");
    std::printf("{\"passed\":true,\"cases\":%u,\"performance\":false}\n",count);return 0;
  }catch(const std::exception& e){std::fprintf(stderr,"Fixture failed: %s\n",e.what());return 1;}
}
