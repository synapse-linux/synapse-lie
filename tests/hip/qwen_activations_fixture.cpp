// SPDX-License-Identifier: MIT
// Original-archive versus owned HIP bit witness, not a benchmark or inference.
#include "lie/hip_qwen_activations.h"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
namespace original=gufo::models::qwen38_flash_next::rocm;
static bool cleanup_failed=false;
static void check(hipError_t code) {
  if(code!=hipSuccess)throw std::runtime_error(hipGetErrorString(code));
}
static void cleanup(hipError_t code) noexcept {
  if(code!=hipSuccess){cleanup_failed=true;std::fprintf(stderr,"HIP cleanup failed: %s\n",hipGetErrorString(code));}
}
struct Buffer {
  void* data=nullptr;
  explicit Buffer(std::size_t bytes){check(hipMalloc(&data,bytes));}
  ~Buffer(){if(data)cleanup(hipFree(data));}
  Buffer(const Buffer&)=delete;Buffer& operator=(const Buffer&)=delete;
};
struct Stream {
  hipStream_t value=nullptr;
  Stream(){check(hipStreamCreate(&value));}
  ~Stream(){cleanup(hipStreamDestroy(value));}
};
struct Graph {
  hipGraph_t value=nullptr;hipGraphExec_t exec=nullptr;
  ~Graph(){if(exec)cleanup(hipGraphExecDestroy(exec));if(value)cleanup(hipGraphDestroy(value));}
};
static void run(unsigned op,std::size_t count,bool edge,bool capture,unsigned index) {
  std::vector<float> x(count),up(count);
  std::vector<std::uint16_t> half(count);
  const std::uint32_t extremes[]={0u,0x80000000u,1u,0x807fffffu,0x3f801000u,
      0x3f808000u,0x7f7fffffu,0x7f800000u,0xff800000u,0x7fc01234u,0x7fa01234u};
  const std::uint16_t half_extremes[]={0u,0x8000u,1u,0x83ffu,0x3c01u,0x7bffu,
      0x7c00u,0xfc00u,0x7e01u,0xfd01u};
  std::uint32_t seed=0x31482759u+op;
  const std::size_t bytes=count*((op==0||op==1||op==5)?2:4);
  Buffer dx(count*4),du(count*4),dh(count*2),dr(bytes+16),dc(bytes+16);
  Stream stream;
  auto inputs=[&](unsigned pass){
    for(std::size_t i=0;i<count;++i){
      seed=seed*1664525u+1013904223u;
      const float normal=static_cast<float>(int((seed>>16)&2047u)-1024)/128.0f;
      x[i]=edge?std::bit_cast<float>(extremes[(i+pass)%11]):normal;
      up[i]=normal/4.0f;
      half[i]=edge?half_extremes[(i+pass)%10]:std::bit_cast<std::uint16_t>(__float2half(normal));
    }
    check(hipMemcpy(dx.data,x.data(),count*4,hipMemcpyHostToDevice));
    check(hipMemcpy(du.data,up.data(),count*4,hipMemcpyHostToDevice));
    check(hipMemcpy(dh.data,half.data(),count*2,hipMemcpyHostToDevice));
    check(hipMemset(dr.data,0xa5,bytes+16));check(hipMemset(dc.data,0xa5,bytes+16));
    if(op==3||op==4||op==6){
      check(hipMemcpy(dr.data,x.data(),bytes,hipMemcpyHostToDevice));
      check(hipMemcpy(dc.data,x.data(),bytes,hipMemcpyHostToDevice));
    }
  };
  auto launch=[&]{
    bool accepted=false;
    const auto* input=static_cast<const float*>(dx.data);
    const auto* other=static_cast<const float*>(du.data);
    switch(op){
    case 0:case 1:
      original::NarrowActivations(input,dr.data,op==1,count,stream.value);
      accepted=lie_hip_qwen_narrow(input,dc.data,op==1?30:1,count,stream.value);break;
    case 2:
      original::WidenHalf(static_cast<const __half*>(dh.data),static_cast<float*>(dr.data),count,stream.value);
      accepted=lie_hip_qwen_widen_half(dh.data,static_cast<float*>(dc.data),count,stream.value);break;
    case 3:{
      const float scale=count%3==0?0.25f:count%3==1?-2.0f:0.0f;
      original::SiluScale(static_cast<float*>(dr.data),scale,count,stream.value);
      accepted=lie_hip_qwen_silu_scale(static_cast<float*>(dc.data),scale,count,stream.value);break;}
    case 4:
      original::Swiglu(static_cast<float*>(dr.data),other,count,stream.value);
      accepted=lie_hip_qwen_swiglu(static_cast<float*>(dc.data),other,count,stream.value);break;
    case 5:
      original::SwigluHalf(input,other,static_cast<__half*>(dr.data),count,stream.value);
      accepted=lie_hip_qwen_swiglu_half(input,other,dc.data,count,stream.value);break;
    case 6:
      original::SigmoidMul(static_cast<float*>(dr.data),other,count,stream.value);
      accepted=lie_hip_qwen_sigmoid_mul(static_cast<float*>(dc.data),other,count,stream.value);break;
    }
    if(!accepted)throw std::runtime_error("owned activation binding refused");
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
  std::vector<std::uint8_t> a(bytes+16),b(bytes+16);
  check(hipMemcpy(a.data(),dr.data,a.size(),hipMemcpyDeviceToHost));
  check(hipMemcpy(b.data(),dc.data,b.size(),hipMemcpyDeviceToHost));
  std::size_t mismatch=0;bool guard=true;
  for(std::size_t i=0;i<bytes;++i)mismatch+=a[i]!=b[i];
  for(std::size_t i=bytes;i<bytes+16;++i)guard&=a[i]==0xa5&&b[i]==0xa5;
  std::printf("{\"case\":%u,\"operation\":%u,\"count\":%zu,\"edge\":%s,\"graph\":%s,\"bytes\":%zu,\"mismatched_bytes\":%zu,\"tail_guard\":%s}\n",
      index,op,count,edge?"true":"false",capture?"true":"false",bytes,mismatch,guard?"true":"false");
  std::fflush(stdout);
  if(mismatch||!guard)throw std::runtime_error("activation bit parity or tail guard failed");
}
static bool invalid_bindings(){
  // Invalid host bindings refuse before enqueue, including under GPU masking.
  return !lie_hip_qwen_narrow(nullptr,nullptr,1,1,nullptr)&&
    !lie_hip_qwen_silu_scale(nullptr,1,1,nullptr)&&
    !lie_hip_qwen_swiglu(nullptr,nullptr,1,nullptr)&&
    !lie_hip_qwen_swiglu_half(nullptr,nullptr,nullptr,1,nullptr)&&
    !lie_hip_qwen_sigmoid_mul(nullptr,nullptr,1,nullptr)&&
    !lie_hip_qwen_widen_half(nullptr,nullptr,1,nullptr)&&
    lie_hip_qwen_widen_half(nullptr,nullptr,0,nullptr);
}
int main(int argc,char** argv){
  if(!invalid_bindings()){std::fputs("Host refusal contract failed\n",stderr);return 1;}
  if(argc==2&&!std::strcmp(argv[1],"--build-info")){
    std::puts("{\"fixture\":\"qwen-activations-extraction-v1\",\"target\":\"gfx1151\",\"cases\":252,\"performance\":false}");return 0;
  }
  if(argc!=1){std::fputs("Unsupported argument\n",stderr);return 2;}
  try{
    hipDeviceProp_t prop{};check(hipGetDeviceProperties(&prop,0));
    if(std::string(prop.gcnArchName).find("gfx1151")!=0||prop.warpSize!=32)
      throw std::runtime_error("fixture requires gfx1151 wave32");
    std::puts("{\"device\":\"gfx1151\",\"wave_size\":32}");
    unsigned cases=0;
    for(unsigned op=0;op<7;++op)
      for(std::size_t count:{1u,3u,4u,31u,32u,255u,256u,257u,10240u})
        for(bool edge:{false,true})for(bool graph:{false,true})run(op,count,edge,graph,++cases);
    if(cases!=252||cleanup_failed)throw std::runtime_error("inventory or cleanup failed");
    std::printf("{\"passed\":true,\"cases\":%u,\"performance\":false}\n",cases);return 0;
  }catch(const std::exception& e){std::fprintf(stderr,"Fixture failed: %s\n",e.what());return 1;}
}
