// SPDX-License-Identifier: MIT
// Fixed operands: the new Gufo cache grid versus the retained eight-row route.
#include "lie/hip_qwen_vector.h"
#include "fixture_resources.hpp"
#include <hip/hip_fp16.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>
using namespace lie::hip_fixture;
struct Shape { unsigned n,m,k; };
static bool run(Shape s,unsigned pattern,bool graph,unsigned index) {
  lie_qwen_q8_1_plan stage{};
  lie_qwen_vector_plan plan{};
  if(!lie_qwen_q8_1_contiguous(s.n,s.k,&stage)||
     !lie_qwen_vector_cache_plan_make(s.n,s.m,s.k,false,&plan))
    throw std::runtime_error("cache plan refused frozen shape");
  const std::size_t count=std::size_t(s.n)*s.m;
  const std::size_t weight_bytes=std::size_t(s.m)*s.k/32*34;
  Buffer input(std::size_t(s.n)*s.k*4),weights(weight_bytes),quant(stage.bytes),
         actual((count+16)*4),reference((count+16)*4);
  Stream stream;
  std::uint32_t seed=0x84ac9371u;
  auto random=[&]{seed=seed*1664525u+1013904223u;return seed;};
  auto fill=[&](unsigned pass){
    std::vector<float> x(std::size_t(s.n)*s.k);
    const float ties[]={-127,127,-1.5f,1.5f,-0.5f,0.5f,0,-0.0f,1e-6f,-1e-6f};
    for(std::size_t i=0;i<x.size();++i)x[i]=pattern==0?0.0f:
      pattern==1?float(int((random()>>16)&2047u)-1024)/128.0f:ties[(i+pass)%10];
    std::vector<std::uint8_t> w(weight_bytes);
    for(std::size_t i=0;i<w.size();i+=34){
      const __half scale=__float2half(float((random()%31)+1)/4096.0f);
      std::memcpy(w.data()+i,&scale,2);
      for(unsigned k=2;k<34;++k)w[i+k]=static_cast<std::uint8_t>(random()>>24);
    }
    check(hipMemcpy(input.data,x.data(),x.size()*4,hipMemcpyHostToDevice));
    check(hipMemcpy(weights.data,w.data(),w.size(),hipMemcpyHostToDevice));
    check(hipMemset(actual.data,0xa5,(count+16)*4));
    check(hipMemset(reference.data,0xa5,(count+16)*4));
  };
  auto launch=[&]{
    if(lie_hip_qwen_quantize_q8_1(static_cast<float*>(input.data),quant.data,s.n,s.k,stream.value))
      throw std::runtime_error("quantizer enqueue failed");
    if(lie_hip_qwen_q8_vector_cache(weights.data,nullptr,quant.data,
        static_cast<float*>(actual.data),s.m,s.n,s.k,stream.value))
      throw std::runtime_error("cache projection enqueue failed");
    const std::size_t stride=stage.bytes/s.n;
    for(unsigned first=0;first<s.n;first+=8){
      const unsigned n=std::min(8u,s.n-first);
      if(lie_hip_qwen_q8_vector(weights.data,nullptr,
          static_cast<std::uint8_t*>(quant.data)+std::size_t(first)*stride,
          static_cast<float*>(reference.data)+std::size_t(first)*s.m,
          s.m,n,s.k,stream.value))throw std::runtime_error("reference enqueue failed");
    }
  };
  fill(0);
  Graph capture;
  if(graph){
    check(hipStreamBeginCapture(stream.value,hipStreamCaptureModeGlobal));
    launch();check(hipStreamEndCapture(stream.value,&capture.value));
    check(hipGraphInstantiate(&capture.exec,capture.value,nullptr,nullptr,0));
  }
  bool all=true;
  for(unsigned pass=0;pass<(graph?2u:1u);++pass){
    if(pass)fill(pass);
    if(graph)check(hipGraphLaunch(capture.exec,stream.value));else launch();
    check(hipStreamSynchronize(stream.value));
    std::vector<float>a(count+16),b(count+16);
    check(hipMemcpy(a.data(),actual.data,a.size()*4,hipMemcpyDeviceToHost));
    check(hipMemcpy(b.data(),reference.data,b.size()*4,hipMemcpyDeviceToHost));
    std::size_t different=0,nonfinite=0;double max_abs=0;
    for(std::size_t i=0;i<count;++i){
      different+=std::memcmp(&a[i],&b[i],4)!=0;
      nonfinite+=!std::isfinite(a[i])||!std::isfinite(b[i]);
      max_abs=std::max(max_abs,std::abs(double(a[i])-double(b[i])));
    }
    bool guards=true;
    for(std::size_t i=count;i<count+16;++i){
      std::uint32_t av,bv;std::memcpy(&av,&a[i],4);std::memcpy(&bv,&b[i],4);
      guards&=av==0xa5a5a5a5u&&bv==0xa5a5a5a5u;
    }
    const bool pass_ok=!different&&!nonfinite&&guards;all&=pass_ok;
    std::printf("{\"case\":%u,\"n\":%u,\"m\":%u,\"k\":%u,\"pattern\":%u,\"graph\":%s,\"pass\":%u,\"route\":%u,\"grid_y\":%u,\"different\":%zu,\"nonfinite\":%zu,\"max_abs\":%.17g,\"guards\":%s,\"passed\":%s}\n",
      index,s.n,s.m,s.k,pattern,graph?"true":"false",pass,unsigned(plan.route),
      plan.grid_y,different,nonfinite,max_abs,guards?"true":"false",pass_ok?"true":"false");
    std::fflush(stdout);
  }
  return all;
}
int main(int argc,char**argv){
  if(argc==2&&!std::strcmp(argv[1],"--build-info")){
    std::puts("{\"fixture\":\"qwen-q8-cache-grid-v1\",\"target\":\"gfx1151\",\"cases\":198,\"reports\":297,\"performance\":false}");return 0;
  }
  if(argc!=1)return 2;
  try{
    hipDeviceProp_t prop{};check(hipGetDeviceProperties(&prop,0));
    if(std::string(prop.gcnArchName).find("gfx1151")!=0||prop.warpSize!=32)
      throw std::runtime_error("requires gfx1151 wave32");
    unsigned index=0;bool ok=true;
    for(Shape shape:std::vector<Shape>{{8,1024,2560},{9,1024,2560},{16,1024,2560},{31,1024,2560},{32,1024,2560},{64,1024,2560},{96,1024,2560},{2016,1024,2560},
      {8,2560,2560},{9,2560,2560},{16,2560,2560},{31,2560,2560},{32,2560,2560},{64,2560,2560},{96,2560,2560},{2016,2560,2560},{8192,2560,2560},
      {8,10240,2560},{9,10240,2560},{16,10240,2560},{31,10240,2560},{32,10240,2560},{64,10240,2560},{96,10240,2560},{2016,10240,2560},
      {8,10240,320},{9,10240,320},{16,10240,320},{31,10240,320},{32,10240,320},{64,10240,320},{96,10240,320},{2016,10240,320}})
      for(unsigned pattern=0;pattern<3;++pattern)for(bool graph:{false,true})
        ok=run(shape,pattern,graph,index++)&&ok;
    std::printf("{\"complete\":true,\"cases\":%u,\"passed\":%s,\"performance\":false}\n",index,ok&&!cleanup_failed?"true":"false");
    return ok&&!cleanup_failed?0:1;
  }catch(const std::exception&e){std::fprintf(stderr,"Q8 cache fixture: %s\n",e.what());return 1;}
}
