// SPDX-License-Identifier: MIT
// Original selected HC operators versus the C17-plan/owned-HIP extraction.
#include "lie/hip_qwen_hc.h"
#include "lie/qwen_stage.h"
#include "fixture_resources.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include <hip/hip_fp16.h>
#include <cstring>
#include <memory>
#include <string>
#include <vector>
using namespace lie::hip_fixture;
namespace original=gufo::models::qwen38_flash_next::rocm;
struct Shape {unsigned op,n,h,s,parts,used,stride;bool decode;unsigned options;};
// options: gamma=1, extra half output=2, Q8 side output=4, inject weights=8.
static void run(Shape shape,unsigned pattern,bool capture,unsigned index) {
  auto [op,n,h,s,parts,used,stride,decode,options]=shape;
  lie_qwen_hc_shape geometry{n,h,s,parts,used,stride,320,decode};lie_qwen_hc_plan plan{};
  if(!lie_qwen_hc_plan_make(static_cast<lie_qwen_hc_operation>(op),&geometry,&plan))throw std::runtime_error("fixture plan refused");
  const std::size_t hc=std::size_t(h)*s,rows=std::size_t(n)*hc;
  const bool expert_half=op==8||op==10;
  const bool xn_half=op==4||op==8;
  const auto inject_count=std::size_t(n)*s*(op<=2||op==12?plan.inject_parts:parts);
  lie_qwen_q8_stage_plan q{};
  if(options&4)if(!lie_qwen_q8_stage_plan_make(n,op==2?h:hc,&q))throw std::runtime_error("fixture Q8 geometry");
  Buffer input(rows*4),gate(std::max(rows,std::size_t(n-1)*stride+1)*4),iw(s*hc*4),
      block(std::size_t(n)*h*4),expert(std::max(std::size_t(h),std::size_t(n)*used*h)*(expert_half?2:4)),
      weights(std::max(std::size_t(1),std::size_t(n)*used)*4),shared(std::size_t(n)*h*4),
      inject_input(std::max(std::size_t(1),inject_count)*4),gamma_input(hc*4),
      scales_input(std::size_t(n)*s*4),up(std::size_t(4)*h*320*2),low_rank(std::size_t(n)*320*2);
  enum {RES,MIXED,XN,NORM_HALF,MIXED_HALF,Q8,INJECT,SCALES,OUT};
  const std::vector<std::size_t> sizes={rows*4,std::size_t(n)*h*4,rows*(xn_half?2:4),rows*2,
      std::size_t(n)*h*2,q.bytes,inject_count*4,std::size_t(n)*s*4,rows*4};
  std::vector<std::unique_ptr<Buffer>> control,owned;
  for(auto count:sizes){control.push_back(std::make_unique<Buffer>(count+32));owned.push_back(std::make_unique<Buffer>(count+32));}
  Stream owner;
  auto fill=[&](unsigned pass) {
    std::uint32_t seed=0x38159741u+pass;
    auto value=[&] {seed=seed*1664525u+1013904223u;return pattern==0?0.0f:pattern==1?float(int((seed>>16)&2047u)-1024)/1024.0f:float(int(seed%17)-8)/8.0f;};
    auto floats=[&](Buffer& b,std::size_t count,float scale=1.0f,float offset=0.0f) {
      std::vector<float> a(count);for(auto& x:a)x=offset+scale*value();check(hipMemcpy(b.data,a.data(),count*4,hipMemcpyHostToDevice));
    };
    auto halves=[&](Buffer& b,std::size_t count,float scale) {
      std::vector<__half> a(count);for(auto& x:a)x=__float2half(scale*value());check(hipMemcpy(b.data,a.data(),count*2,hipMemcpyHostToDevice));
    };
    check(hipMemset(input.data,0,rows*4));
    if(op==2)halves(input,rows,1.0f);else floats(input,rows);
    floats(gate,std::max(rows,std::size_t(n-1)*stride+1),4.0f);
    floats(iw,s*hc,1.0f/64);floats(block,std::size_t(n)*h,1.0f/4);
    if(expert_half)halves(expert,std::max(std::size_t(h),std::size_t(n)*used*h),1.0f/4);
    else floats(expert,std::max(std::size_t(h),std::size_t(n)*used*h),1.0f/4);
    floats(weights,std::max(std::size_t(1),std::size_t(n)*used),1.0f/32);
    floats(shared,std::size_t(n)*h,1.0f/4);floats(inject_input,std::max(std::size_t(1),inject_count));
    floats(gamma_input,hc,1.0f/16,1.0f);floats(scales_input,std::size_t(n)*s,1.0f/16,1.0f);
    halves(up,std::size_t(4)*h*320,1.0f/32);halves(low_rank,std::size_t(n)*320,1.0f/8);
    for(auto* a:{&control,&owned}) {
      for(std::size_t i=0;i<sizes.size();++i)check(hipMemset((*a)[i]->data,0xa5,sizes[i]+32));
      // Mutable residuals start identical; all side-output padding stays poison.
      check(hipMemcpy((*a)[RES]->data,input.data,rows*4,hipMemcpyDeviceToDevice));
    }
  };
  auto launch_one=[&](bool old,auto& buffers) {
    auto fp=[&](unsigned id){return static_cast<float*>(buffers[id]->data);};
    auto hp=[&](unsigned id){return static_cast<__half*>(buffers[id]->data);};
    float* res=fp(RES);float* mixed=fp(MIXED);float* out=fp(OUT);
    float* norm_scales=fp(SCALES);
    const float* residual=static_cast<const float*>(input.data);
    const float* gamma=(options&1)?static_cast<const float*>(gamma_input.data):nullptr;
    const float* norm_gamma=gamma;const float* scales=static_cast<const float*>(scales_input.data);
    const float* norm_scales_input=scales;
    const float* inject_w=(options&8)?static_cast<const float*>(iw.data):nullptr;
    const float* gate_ptr=static_cast<const float*>(gate.data);
    const float* block_out=static_cast<const float*>(block.data);
    const float* weights_ptr=static_cast<const float*>(weights.data);
    const float* shared_out=static_cast<const float*>(shared.data);
    const float* inject_in=static_cast<const float*>(inject_input.data);
    float* inject_out=fp(INJECT);
    auto* norm_half=(options&2)?hp(NORM_HALF):nullptr;
    auto* mixed_half=(options&2)?hp(MIXED_HALF):nullptr;
    void* xn_q8=(options&4)?buffers[Q8]->data:nullptr;void* mixed_q8=xn_q8;
    hipStream_t stream=owner.value;float eps=1.0e-6f;
    bool accepted=true;
    switch(op) {
    case 0: if(old){original::HcMixEpilogue(static_cast<const float*>(input.data),gate_ptr,inject_w,mixed,inject_out,n,h,s,stream);} else accepted=lie_hip_qwen_hc_mix(static_cast<const float*>(input.data),gate_ptr,inject_w,mixed,inject_out,n,h,s,stream);break;
    case 1: if(old){original::HcMixEpilogueVec4(static_cast<const float*>(input.data),gate_ptr,inject_w,mixed,inject_out,n,h,s,stream);} else accepted=lie_hip_qwen_hc_mix_vec4(static_cast<const float*>(input.data),gate_ptr,inject_w,mixed,inject_out,n,h,s,stream);break;
    case 2: if(old){original::HcMixEpilogueVec4F16(static_cast<const __half*>(input.data),gate_ptr,inject_w,mixed,mixed_half,mixed_q8,inject_out,n,h,stream);} else accepted=lie_hip_qwen_hc_mix_f16(static_cast<const __half*>(input.data),gate_ptr,inject_w,mixed,mixed_half,mixed_q8,inject_out,n,h,stream);break;
    case 3: if(old){original::HcCombine(res,block_out,inject_in,parts,gamma,fp(XN),n,h,s,eps,stream,decode);} else accepted=lie_hip_qwen_hc_combine(res,block_out,inject_in,parts,gamma,fp(XN),n,h,s,eps,stream,decode);break;
    case 5: if(old)accepted=original::HcCombineF32Half(res,block_out,inject_in,parts,gamma,fp(XN),norm_half,n,h,s,eps,stream); else accepted=lie_hip_qwen_hc_combine_f32_half(res,block_out,inject_in,parts,gamma,fp(XN),norm_half,n,h,s,eps,stream);break;
    case 6: if(old)accepted=original::HcCombineMoeF32(res,static_cast<const float*>(expert.data),weights_ptr,shared_out,gate_ptr,stride,used,inject_in,parts,gamma,fp(XN),n,h,s,eps,stream); else accepted=lie_hip_qwen_hc_moe_f32(res,static_cast<const float*>(expert.data),weights_ptr,shared_out,gate_ptr,stride,used,inject_in,parts,gamma,fp(XN),n,h,s,eps,stream);break;
    case 7: if(old)accepted=original::HcCombineMoeF32Half(res,static_cast<const float*>(expert.data),weights_ptr,shared_out,gate_ptr,stride,used,inject_in,parts,gamma,fp(XN),n,h,s,eps,stream,norm_half); else accepted=lie_hip_qwen_hc_moe_f32_half(res,static_cast<const float*>(expert.data),weights_ptr,shared_out,gate_ptr,stride,used,inject_in,parts,gamma,fp(XN),n,h,s,eps,stream,norm_half);break;
    case 8: if(old)accepted=original::HcCombineMoeF16(res,static_cast<const __half*>(expert.data),weights_ptr,shared_out,gate_ptr,stride,used,inject_in,parts,gamma,hp(XN),xn_q8,n,h,s,eps,stream); else accepted=lie_hip_qwen_hc_moe_f16(res,static_cast<const __half*>(expert.data),weights_ptr,shared_out,gate_ptr,stride,used,inject_in,parts,gamma,hp(XN),xn_q8,n,h,s,eps,stream);break;
    case 4: if(old){original::HcCombineF16(res,block_out,inject_in,parts,gamma,hp(XN),xn_q8,n,h,s,eps,stream);} else accepted=lie_hip_qwen_hc_combine_f16(res,block_out,inject_in,parts,gamma,hp(XN),xn_q8,n,h,s,eps,stream);break;
    case 9: if(old)accepted=original::HcCombineMoeDeferredNorm(res,static_cast<const float*>(expert.data),weights_ptr,shared_out,gate_ptr,stride,used,inject_in,parts,gamma,norm_scales,n,h,s,eps,stream,norm_half); else accepted=lie_hip_qwen_hc_deferred_f32(res,static_cast<const float*>(expert.data),weights_ptr,shared_out,gate_ptr,stride,used,inject_in,parts,gamma,norm_scales,n,h,s,eps,stream,norm_half);break;
    case 11: if(old)accepted=original::ReconstructHcNorm(residual,scales,gamma,out,n,stream); else accepted=lie_hip_qwen_hc_reconstruct(residual,scales,gamma,out,n,stream);break;
    case 12: if(old)accepted=original::HcMixDeferredNorm(up.data,static_cast<const __half*>(low_rank.data),static_cast<const float*>(input.data),inject_w,mixed,mixed_half,inject_out,n,h,320,stream,norm_scales_input,norm_gamma); else accepted=lie_hip_qwen_hc_mix_deferred(up.data,static_cast<const __half*>(low_rank.data),static_cast<const float*>(input.data),inject_w,mixed,mixed_half,inject_out,n,h,320,stream,norm_scales_input,norm_gamma);break;
    case 10: if(old)accepted=original::HcCombineMoeHalfDeferredNorm(res,static_cast<const __half*>(expert.data),weights_ptr,shared_out,gate_ptr,stride,used,inject_in,parts,gamma,norm_scales,n,h,s,eps,stream,norm_half); else accepted=lie_hip_qwen_hc_deferred_half(res,static_cast<const __half*>(expert.data),weights_ptr,shared_out,gate_ptr,stride,used,inject_in,parts,gamma,norm_scales,n,h,s,eps,stream,norm_half);break;
    default:throw std::runtime_error("unknown HC fixture operation");
    }
    if(!accepted)throw std::runtime_error("original/owned HC enqueue refused");
  };
  auto launch=[&] {launch_one(true,control);launch_one(false,owned);check(hipGetLastError());};
  auto compare=[&](unsigned pass) {
    std::size_t bytes=0,mismatch=0;bool guard=true;
    for(std::size_t j=0;j<sizes.size();++j) {
      std::vector<std::uint8_t> a(sizes[j]+32),b(sizes[j]+32);
      check(hipMemcpy(a.data(),control[j]->data,a.size(),hipMemcpyDeviceToHost));
      check(hipMemcpy(b.data(),owned[j]->data,b.size(),hipMemcpyDeviceToHost));
      for(std::size_t i=0;i<sizes[j];++i)mismatch+=a[i]!=b[i];
      for(std::size_t i=sizes[j];i<sizes[j]+32;++i)guard&=a[i]==0xa5&&b[i]==0xa5;
      bytes+=sizes[j];
    }
    std::printf("{\"case\":%u,\"pass\":%u,\"op\":%u,\"rows\":%u,\"hidden\":%u,\"streams\":%u,\"used\":%u,\"parts\":%u,\"options\":%u,\"pattern\":%u,\"graph\":%s,\"bytes\":%zu,\"mismatched_bytes\":%zu,\"tail_guard\":%s}\n",index,pass,op,n,h,s,used,parts,options,pattern,capture?"true":"false",bytes,mismatch,guard?"true":"false");
    std::fflush(stdout);if(mismatch||!guard)throw std::runtime_error("HC numerical/tail parity differs");
  };
  fill(0);
  if(capture){Graph graph;check(hipStreamBeginCapture(owner.value,hipStreamCaptureModeThreadLocal));launch();check(hipStreamEndCapture(owner.value,&graph.value));check(hipGraphInstantiate(&graph.exec,graph.value,nullptr,nullptr,0));check(hipGraphLaunch(graph.exec,owner.value));check(hipStreamSynchronize(owner.value));compare(0);fill(1);check(hipGraphLaunch(graph.exec,owner.value));check(hipStreamSynchronize(owner.value));compare(1);}
  else{launch();check(hipStreamSynchronize(owner.value));compare(0);}
}
int main(int argc,char** argv) {
  if(argc==2&&!std::strcmp(argv[1],"--build-info")){std::puts("{\"fixture\":\"qwen-hc-extraction-v1\",\"target\":\"gfx1151\",\"cases\":240,\"reports\":360,\"performance\":false}");return 0;}
  if(argc!=1)return 2;
  try {
    hipDeviceProp_t p{};check(hipGetDeviceProperties(&p,0));if(std::string(p.gcnArchName).find("gfx1151")!=0||p.warpSize!=32)throw std::runtime_error("requires gfx1151 wave32");
    const Shape shapes[]={
      {0,1,31,3,1,0,0,false,0},{0,17,257,8,2,0,0,false,8},
      {1,1,31,3,1,0,0,false,0},{1,17,2560,4,3,0,0,false,8},{1,31,2564,4,3,0,0,false,8},
      {2,1,128,4,1,0,0,false,0},{2,17,2560,4,3,0,0,false,14},{2,17,2564,4,3,0,0,false,10},
      {3,1,31,3,0,0,0,true,0},{3,1,2560,4,10,0,0,true,1},{3,15,2560,4,3,0,0,false,1},
      {3,16,2560,4,3,0,0,false,1},{3,16,2560,4,3,0,0,true,1},{3,17,128,4,0,0,0,false,0},
      {3,17,2688,4,3,0,0,false,1},
      {4,1,128,4,1,0,0,false,5},{4,1,2560,4,3,0,0,false,5},{4,17,2688,4,3,0,0,false,5},
      {4,17,128,3,0,0,0,false,0},{4,17,128,3,1,0,0,false,5},
      {5,16,2560,4,10,0,0,false,3},{5,17,2560,4,3,0,0,false,3},
      {6,16,2560,4,10,1,2,false,0},{6,17,2560,4,3,32,33,false,1},
      {7,16,2560,4,10,1,2,false,3},{7,17,2560,4,3,8,257,false,3},
      {8,1,128,4,0,0,0,false,5},{8,17,3072,4,3,33,34,false,5},{8,17,2560,4,10,8,257,false,5},
      {9,16,2560,4,10,1,2,false,3},{9,17,2560,4,3,32,33,false,3},{9,2048,2560,4,3,8,257,false,3},
      {10,16,2560,4,10,1,2,false,3},{10,17,2560,4,3,32,33,false,3},{10,2048,2560,4,3,8,257,false,3},
      {11,1,2560,4,0,0,0,false,1},{11,2048,2560,4,0,0,0,false,1},
      {12,96,2560,4,3,0,0,false,1},{12,129,2560,4,3,0,0,false,11},{12,2048,2560,4,3,0,0,false,11}
    };
    static_assert(sizeof(shapes)/sizeof(*shapes)==40);
    unsigned count=0;for(auto shape:shapes)for(unsigned pattern=0;pattern<3;++pattern)for(bool graph:{false,true})run(shape,pattern,graph,++count);
    if(count!=240||cleanup_failed)throw std::runtime_error("HC fixture inventory/retirement differs");
    std::printf("{\"passed\":true,\"cases\":%u,\"performance\":false}\n",count);return 0;
  }catch(const std::exception& e){std::fprintf(stderr,"Fixture failed: %s\n",e.what());return 1;}
}
