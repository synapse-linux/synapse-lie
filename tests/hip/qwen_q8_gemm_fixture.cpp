// SPDX-License-Identifier: MIT
// Preserved selected original GPU arithmetic versus the owned Q8 ports.
// Fixed operands, exact output bits and tails; no model or throughput claim.
#include "lie/qwen_gemm.h"
#include "lie/qwen_stage.h"
#include "lie/hip_qwen_q8_gemm.h"
#include "fixture_resources.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include <hip/hip_fp16.h>
#include <cstring>
#include <string>
#include <vector>
namespace original=gufo::models::qwen38_flash_next::rocm;
using namespace lie::hip_fixture;
struct Q8 { __half scale;std::int8_t codes[32]; };
static_assert(sizeof(Q8)==34);
struct Shape { unsigned operation;std::size_t n,m,k; };
static void run(Shape shape,unsigned pattern,bool capture,unsigned index) {
  const auto [op,n,m,k]=shape;
  lie_qwen_q8_gemm_plan plan{};lie_qwen_q8_stage_plan stage{};
  if(!lie_qwen_q8_gemm_plan_make(static_cast<lie_qwen_q8_gemm_operation>(op),n,m,k,&plan)||
     !lie_qwen_q8_stage_plan_make(n,k,&stage))throw std::runtime_error("invalid fixture geometry");
  const auto weight_count=m*(k/32),output_bytes=n*m*(op==0?4:2),input_count=n*k;
  std::vector<Q8> w(weight_count),up(weight_count);
  std::vector<float> input(input_count);
  Buffer dw(w.size()*sizeof(Q8)),du(up.size()*sizeof(Q8)),dx(input_count*4),dt(stage.bytes),
      dr(output_bytes+32),dc(output_bytes+32);
  Stream stream;
  auto inputs=[&](unsigned pass){
    std::uint32_t seed=0x51863729u+pass;
    for(std::size_t i=0;i<weight_count;++i){
      seed=seed*1664525u+1013904223u;
      const float scale=pattern==0?0.0f:pattern==1?(int((seed>>16)&15u)-8)/512.0f:
          (i%5==0?0.0f:i%5==1?0.00006103515625f:i%5==2?-0.0078125f:0.00390625f);
      w[i].scale=__float2half(scale);up[i].scale=__float2half(-scale/2.0f);
      for(unsigned j=0;j<32;++j){
        seed=seed*1664525u+1013904223u;
        const std::int8_t q=pattern==2?(j%2?-128:127):static_cast<std::int8_t>((seed>>24)&255u);
        w[i].codes[j]=q;up[i].codes[j]=static_cast<std::int8_t>((seed>>16)&255u);
      }
    }
    for(std::size_t i=0;i<input_count;++i){
      seed=seed*1664525u+1013904223u;
      input[i]=pattern==0?0.0f:pattern==1?(int((seed>>16)&2047u)-1024)/128.0f:
          (i%7==0?0.0f:i%7==1?-127.0f:i%7==2?127.0f:i%7==3?0.5f:i%7==4?-0.5f:0.015625f);
    }
    check(hipMemcpy(dw.data,w.data(),w.size()*sizeof(Q8),hipMemcpyHostToDevice));
    check(hipMemcpy(du.data,up.data(),up.size()*sizeof(Q8),hipMemcpyHostToDevice));
    check(hipMemcpy(dx.data,input.data(),input_count*4,hipMemcpyHostToDevice));
    check(hipMemset(dt.data,0,stage.bytes));
    check(hipMemset(dr.data,0xa5,output_bytes+32));check(hipMemset(dc.data,0xa5,output_bytes+32));
  };
  auto launch=[&]{
    original::QuantizeQ8Tiled(static_cast<const float*>(dx.data),dt.data,n,k,stream.value);
    bool a=false,b=false;
    if(op==0){
      a=original::W8A8Gemm(dw.data,dt.data,static_cast<float*>(dr.data),n,m,k,stream.value);
      b=lie_hip_qwen_w8a8_gemm(dw.data,dt.data,static_cast<float*>(dc.data),n,m,k,stream.value);
    }else if(op==1){
      a=original::HcDownF16Gemm(dw.data,dt.data,static_cast<__half*>(dr.data),n,stream.value);
      b=lie_hip_qwen_hc_down_q8_half(dw.data,dt.data,dc.data,n,stream.value);
    }else{
      a=original::SharedQ8PairHalf(dw.data,du.data,dt.data,static_cast<__half*>(dr.data),n,m,k,stream.value);
      b=lie_hip_qwen_shared_q8_pair_half(dw.data,du.data,dt.data,dc.data,n,m,k,stream.value);
    }
    if(!a||!b)throw std::runtime_error("original or owned binding refused");
  };
  auto compare=[&](unsigned pass){
    std::vector<std::uint8_t> a(output_bytes+32),b(output_bytes+32);
    check(hipMemcpy(a.data(),dr.data,a.size(),hipMemcpyDeviceToHost));
    check(hipMemcpy(b.data(),dc.data,b.size(),hipMemcpyDeviceToHost));
    std::size_t mismatch=0;bool guard=true;
    for(std::size_t i=0;i<output_bytes;++i)mismatch+=a[i]!=b[i];
    for(std::size_t i=output_bytes;i<output_bytes+32;++i)guard&=a[i]==0xa5&&b[i]==0xa5;
    std::printf("{\"case\":%u,\"pass\":%u,\"operation\":%u,\"rows\":%zu,\"m\":%zu,\"k\":%zu,\"pattern\":%u,\"graph\":%s,\"route\":%u,\"bytes\":%zu,\"mismatched_bytes\":%zu,\"tail_guard\":%s}\n",
      index,pass,op,n,m,k,pattern,capture?"true":"false",static_cast<unsigned>(plan.route),output_bytes,mismatch,guard?"true":"false");
    std::fflush(stdout);
    if(mismatch||!guard)throw std::runtime_error("Q8 GEMM output or tail parity failed");
  };
  inputs(0);
  if(capture){
    Graph graph;
    check(hipStreamBeginCapture(stream.value,hipStreamCaptureModeThreadLocal));launch();
    check(hipStreamEndCapture(stream.value,&graph.value));
    check(hipGraphInstantiate(&graph.exec,graph.value,nullptr,nullptr,0));
    check(hipGraphLaunch(graph.exec,stream.value));check(hipStreamSynchronize(stream.value));compare(0);
    inputs(1);check(hipGraphLaunch(graph.exec,stream.value));check(hipStreamSynchronize(stream.value));compare(1);
  }else {launch();check(hipGetLastError());check(hipStreamSynchronize(stream.value));compare(0);}
}
int main(int argc,char** argv) {
  if(lie_hip_qwen_w8a8_gemm(nullptr,nullptr,nullptr,1,1,32,nullptr)||
     lie_hip_qwen_hc_down_q8_half(nullptr,nullptr,nullptr,96,nullptr)||
     lie_hip_qwen_shared_q8_pair_half(nullptr,nullptr,nullptr,nullptr,96,640,2560,nullptr)){
    std::fputs("Invalid Q8 GEMM binding accepted\n",stderr);return 1;
  }
  if(argc==2&&!std::strcmp(argv[1],"--build-info")){
    std::puts("{\"fixture\":\"qwen-q8-gemm-extraction-v1\",\"target\":\"gfx1151\",\"cases\":114,\"reports\":171,\"performance\":false}");return 0;
  }
  if(argc!=1){std::fputs("Unsupported argument\n",stderr);return 2;}
  try{
    hipDeviceProp_t prop{};check(hipGetDeviceProperties(&prop,0));
    if(std::string(prop.gcnArchName).find("gfx1151")!=0||prop.warpSize!=32)
      throw std::runtime_error("fixture requires gfx1151 (separate wave64 port)");
    const Shape shapes[]={
      {0,1,1,32},{0,8,63,96},{0,63,64,128},{0,64,65,160},{0,65,129,32},
      {0,95,320,96},{0,96,320,96},{0,127,512,160},{0,128,513,128},{0,129,640,96},
      {0,1023,2560,6144},{0,1024,2560,6144},{0,1025,2560,6144},
      {1,96,320,10240},{1,129,320,10240},{1,1024,320,10240},
      {2,96,640,2560},{2,129,640,2560},{2,1024,640,2560}};
    unsigned count=0;
    for(auto shape:shapes)for(unsigned pattern=0;pattern<3;++pattern)
      for(bool graph:{false,true})run(shape,pattern,graph,++count);
    if(count!=114||cleanup_failed)throw std::runtime_error("case inventory or cleanup failed");
    std::printf("{\"passed\":true,\"cases\":%u,\"performance\":false}\n",count);return 0;
  }catch(const std::exception& e){std::fprintf(stderr,"Fixture failed: %s\n",e.what());return 1;}
}
