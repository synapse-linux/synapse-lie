// SPDX-License-Identifier: MIT
// Immutable original kernels versus owned dense/fused projection arithmetic.
#include "lie/hip_qwen_f16_projection.h"
#include "lie/qwen_stage.h"
#include "fixture_resources.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include "src/models/qwen/vision/rope.hpp"
#include <hip/hip_fp16.h>
#include <cstring>
#include <string>
#include <vector>
#include <memory>
namespace original=gufo::models::qwen38_flash_next::rocm;
namespace vision=gufo::models::qwen::vision;
using namespace lie::hip_fixture;
static_assert(sizeof(lie_qwen_device_rope)==sizeof(vision::DeviceRope));
static_assert(offsetof(lie_qwen_device_rope,positions)==offsetof(vision::DeviceRope,positions));
static_assert(offsetof(lie_qwen_device_rope,lie_frequencies)==offsetof(vision::DeviceRope,lie_frequencies));
static_assert(offsetof(lie_qwen_device_rope,lie_rotary_dim)==offsetof(vision::DeviceRope,lie_rotary_dim));
struct Q8 {__half scale;std::int8_t codes[32];};static_assert(sizeof(Q8)==34);
struct Shape {unsigned op;std::size_t n,m,k;};
static void run(Shape shape,unsigned pattern,bool capture,unsigned index) {
  const auto [op,n,m,k]=shape;
  const auto kind=static_cast<lie_qwen_f16_projection_kind>(op);
  lie_qwen_f16_projection_plan plan{};
  if(!lie_qwen_f16_projection_plan_make(kind,n,m,k,&plan))throw std::runtime_error("invalid fixture geometry");
  const bool hc=op>=3&&op<=5;
  const bool half_weights=op==1||op==4||op==5;
  const std::size_t weight_bytes=half_weights?m*k*2:m*(k/32)*34;
  Buffer dw(weight_bytes),dx(n*k*2),dxn(n*10240*4),diw(4*10240*4),dcw(10240*4*4),dh(3*10240*4),
      dqg(256*4),dkg(256*4),dpos(4),daxes((n+7)*3*4),dfreq(32*4),
      drope_ref(sizeof(vision::DeviceRope)),drope_new(sizeof(lie_qwen_device_rope));
  std::vector<std::size_t> sizes;
  if(op<=1)sizes={n*m*4};
  else if(op==2)sizes={n*6144*4,n*6144*4,(n+7)*512*2,(n+7)*512*2};
  else if(hc){lie_qwen_q8_stage_plan q{};if(!lie_qwen_q8_stage_plan_make(n,2560,&q))throw std::runtime_error("Q8 fixture output plan");sizes={n*2560*4,n*2560*2,q.bytes,n*4*3*4};}
  else sizes={n*16384*4,n*10240*4};
  std::vector<std::unique_ptr<Buffer>> ref,owned;
  for(auto bytes:sizes){ref.push_back(std::make_unique<Buffer>(bytes+32));owned.push_back(std::make_unique<Buffer>(bytes+32));}
  Stream stream;
  auto inputs=[&](unsigned pass){
    std::uint32_t seed=0x17458713u+pass;
    auto value=[&]{seed=seed*1664525u+1013904223u;return float(int((seed>>16)&2047u)-1024)/512.0F;};
    if(half_weights){
      std::vector<__half> w(m*k);for(auto& v:w)v=__float2half(pattern==0&&op!=2?0.0f:pattern==1?value()/16.0f:0.00390625f);
      check(hipMemcpy(dw.data,w.data(),weight_bytes,hipMemcpyHostToDevice));
    }else{
      std::vector<Q8> w(m*(k/32));
      for(std::size_t i=0;i<w.size();++i){
        w[i].scale=__float2half(pattern==0&&op!=2?0.0f:pattern==1?value()/256.0f:(i%3?-0.00390625f:0.0f));
        for(unsigned j=0;j<32;++j){seed=seed*1664525u+1013904223u;w[i].codes[j]=pattern==2?(j%2?-128:127):std::int8_t((seed>>24)&255u);}
      }
      check(hipMemcpy(dw.data,w.data(),weight_bytes,hipMemcpyHostToDevice));
    }
    std::vector<__half> x(n*k);for(auto& v:x)v=__float2half(pattern==0&&op!=2?0.0f:value()/8.0f);
    check(hipMemcpy(dx.data,x.data(),x.size()*2,hipMemcpyHostToDevice));
    std::vector<float> xn(n*10240);for(auto& v:xn)v=pattern==0&&op!=2?0.0f:value()/4.0f;
    if(op==3){std::vector<__half> h(xn.size());for(std::size_t i=0;i<h.size();++i)h[i]=__float2half(xn[i]);check(hipMemcpy(dxn.data,h.data(),h.size()*2,hipMemcpyHostToDevice));}
    else check(hipMemcpy(dxn.data,xn.data(),xn.size()*4,hipMemcpyHostToDevice));
    for(auto item:{std::pair<Buffer*,std::size_t>{&diw,4*10240},{&dcw,10240*4},{&dh,3*10240}}){
      std::vector<float> v(item.second);for(auto& a:v)a=value()/16.0f;
      check(hipMemcpy(item.first->data,v.data(),v.size()*4,hipMemcpyHostToDevice));
    }
    std::vector<float> gamma(256);for(auto& a:gamma)a=1.0f+value()/16.0f;
    check(hipMemcpy(dqg.data,gamma.data(),256*4,hipMemcpyHostToDevice));check(hipMemcpy(dkg.data,gamma.data(),256*4,hipMemcpyHostToDevice));
    const std::uint32_t position=7;check(hipMemcpy(dpos.data,&position,4,hipMemcpyHostToDevice));
    std::vector<std::int32_t> axes((n+7)*3);for(std::size_t i=0;i<n+7;++i){axes[i*3]=i;axes[i*3+1]=i/3;axes[i*3+2]=i%5;}
    check(hipMemcpy(daxes.data,axes.data(),axes.size()*4,hipMemcpyHostToDevice));
    std::vector<float> freq(32);for(unsigned i=0;i<32;++i)freq[i]=0.75f/(i+1);
    check(hipMemcpy(dfreq.data,freq.data(),freq.size()*4,hipMemcpyHostToDevice));
    vision::DeviceRope r{};r.positions=static_cast<const std::int32_t*>(daxes.data);r.prefix_length=258;r.delta=-11;
    if(pattern==2){r.lie_frequencies=static_cast<const float*>(dfreq.data);r.lie_attention=1.125f;r.lie_rotary_dim=64;}
    lie_qwen_device_rope c{r.positions,r.prefix_length,r.delta,r.lie_frequencies,r.lie_attention,r.lie_rotary_dim};
    check(hipMemcpy(drope_ref.data,&r,sizeof(r),hipMemcpyHostToDevice));check(hipMemcpy(drope_new.data,&c,sizeof(c),hipMemcpyHostToDevice));
    for(std::size_t i=0;i<sizes.size();++i){check(hipMemset(ref[i]->data,0xa5,sizes[i]+32));check(hipMemset(owned[i]->data,0xa5,sizes[i]+32));}
  };
  auto launch=[&]{
    const auto x=static_cast<const __half*>(dx.data);bool a=false,b=false;
    if(op==0){a=original::DenseF16Gemm(dw.data,x,static_cast<float*>(ref[0]->data),n,m,k,stream.value);b=lie_hip_qwen_dense_f16(dw.data,x,static_cast<float*>(owned[0]->data),n,m,k,stream.value);}
    else if(op==1){a=original::UnquantizedF16Gemm(dw.data,x,static_cast<float*>(ref[0]->data),n,m,k,stream.value);b=lie_hip_qwen_unquantized_f16(dw.data,x,static_cast<float*>(owned[0]->data),n,m,k,stream.value);}
    else if(op==2){
      const auto qg=static_cast<const float*>(dqg.data),kg=static_cast<const float*>(dkg.data);const auto pos=static_cast<const std::uint32_t*>(dpos.data);
      a=original::AttentionF16Gemm(dw.data,x,qg,kg,static_cast<float*>(ref[0]->data),static_cast<float*>(ref[1]->data),static_cast<__half*>(ref[2]->data),static_cast<__half*>(ref[3]->data),n,pos,10000.0f,1e-6f,stream.value,pattern?static_cast<const vision::DeviceRope*>(drope_ref.data):nullptr);
      const lie_qwen_attention_projection_output output{qg,kg,static_cast<float*>(owned[0]->data),static_cast<float*>(owned[1]->data),owned[2]->data,owned[3]->data,pos,10000.0f,1e-6f,pattern?static_cast<const lie_qwen_device_rope*>(drope_new.data):nullptr};
      b=lie_hip_qwen_f16_attention(dw.data,x,&output,n,stream.value);
    }else if(hc){
      const float* iw=pattern?static_cast<const float*>(diw.data):nullptr;
      auto half=[&](auto& v){return pattern?static_cast<__half*>(v[1]->data):nullptr;};
      auto q8=[&](auto& v){return op==5||pattern==2?v[2]->data:nullptr;};
      auto inj=[&](auto& v){return pattern?static_cast<float*>(v[3]->data):nullptr;};
      if(op==3)a=original::HcMixF16Gemm(dw.data,x,static_cast<const __half*>(dxn.data),iw,static_cast<float*>(ref[0]->data),half(ref),q8(ref),inj(ref),n,2560,320,stream.value);
      if(op==4)a=original::HcMixRawF16Gemm(dw.data,x,static_cast<const float*>(dxn.data),iw,static_cast<float*>(ref[0]->data),half(ref),inj(ref),n,2560,320,stream.value);
      if(op==5)a=original::HcMixRawQ8F16Gemm(dw.data,x,static_cast<const float*>(dxn.data),iw,static_cast<float*>(ref[0]->data),half(ref),q8(ref),inj(ref),n,2560,320,stream.value);
      b=lie_hip_qwen_f16_hc_mix(kind,dw.data,x,dxn.data,iw,static_cast<float*>(owned[0]->data),half(owned),op==4?nullptr:q8(owned),inj(owned),n,2560,320,stream.value);
    }else{
      a=original::DenseF16SsmGemm(dw.data,x,static_cast<const float*>(dcw.data),static_cast<const float*>(dh.data),static_cast<float*>(ref[0]->data),static_cast<float*>(ref[1]->data),n,m,k,10240,4,stream.value);
      b=lie_hip_qwen_f16_ssm(dw.data,x,static_cast<const float*>(dcw.data),static_cast<const float*>(dh.data),static_cast<float*>(owned[0]->data),static_cast<float*>(owned[1]->data),n,m,k,10240,4,stream.value);
    }
    if(!a||!b)throw std::runtime_error("original or owned projection refused");
  };
  auto compare=[&](unsigned pass){
    std::size_t mismatch=0,bytes=0,native_nonzero=0;bool guard=true;
    for(std::size_t j=0;j<sizes.size();++j){std::vector<std::uint8_t> a(sizes[j]+32),b(sizes[j]+32);
      check(hipMemcpy(a.data(),ref[j]->data,a.size(),hipMemcpyDeviceToHost));check(hipMemcpy(b.data(),owned[j]->data,b.size(),hipMemcpyDeviceToHost));
      for(std::size_t i=0;i<sizes[j];++i)mismatch+=a[i]!=b[i];
      if(op==2&&pattern==0&&j==0)for(std::size_t i=0;i<sizes[j];i+=4){float v;std::memcpy(&v,a.data()+i,4);native_nonzero+=v!=0.0f;}
      for(std::size_t i=sizes[j];i<sizes[j]+32;++i)guard&=a[i]==0xa5&&b[i]==0xa5;bytes+=sizes[j];}
    std::printf("{\"case\":%u,\"pass\":%u,\"op\":%u,\"rows\":%zu,\"m\":%zu,\"k\":%zu,\"pattern\":%u,\"graph\":%s,\"route\":%u,\"bytes\":%zu,\"mismatched_bytes\":%zu,\"tail_guard\":%s,\"native_nonzero_values\":%zu}\n",index,pass,op,n,m,k,pattern,capture?"true":"false",unsigned(plan.route),bytes,mismatch,guard?"true":"false",native_nonzero);std::fflush(stdout);
    if((op==2&&pattern==0&&!native_nonzero)||mismatch||!guard)throw std::runtime_error("F16 projection output/tail mismatch");
  };
  inputs(0);
  if(capture){Graph graph;check(hipStreamBeginCapture(stream.value,hipStreamCaptureModeThreadLocal));launch();check(hipStreamEndCapture(stream.value,&graph.value));check(hipGraphInstantiate(&graph.exec,graph.value,nullptr,nullptr,0));check(hipGraphLaunch(graph.exec,stream.value));check(hipStreamSynchronize(stream.value));compare(0);inputs(1);check(hipGraphLaunch(graph.exec,stream.value));check(hipStreamSynchronize(stream.value));compare(1);}
  else {launch();check(hipGetLastError());check(hipStreamSynchronize(stream.value));compare(0);}
}
int main(int argc,char** argv) {
  if(lie_hip_qwen_dense_f16(nullptr,nullptr,nullptr,1,1,32,nullptr)||
     lie_hip_qwen_unquantized_f16(nullptr,nullptr,nullptr,1,1,32,nullptr)||
     lie_hip_qwen_f16_attention(nullptr,nullptr,nullptr,1024,nullptr)||
     lie_hip_qwen_f16_hc_mix(LIE_QWEN_F16_HC_MIX_RAW_Q8,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,96,2560,320,nullptr)||
     lie_hip_qwen_f16_ssm(nullptr,nullptr,nullptr,nullptr,nullptr,nullptr,1024,16384,2560,10240,4,nullptr))return 1;
  if(argc==2&&!std::strcmp(argv[1],"--build-info")){std::puts("{\"fixture\":\"qwen-f16-projection-extraction-v2\",\"target\":\"gfx1151\",\"cases\":150,\"reports\":225,\"performance\":false}");return 0;}
  if(argc!=1)return 2;
  try {
    hipDeviceProp_t p{};check(hipGetDeviceProperties(&p,0));if(std::string(p.gcnArchName).find("gfx1151")!=0||p.warpSize!=32)throw std::runtime_error("requires gfx1151 wave32");
    const Shape shapes[]={
      {0,1,1,32},{0,31,65,96},{0,95,320,160},{0,96,320,160},{0,129,513,96},
      {0,1023,10240,320},{0,1024,10240,320},{0,1024,2560,6144},{0,1025,16384,2560},{0,1024,13312,2560},
      {1,17,63,96},{1,96,96,2560},{1,129,513,2560},{1,96,320,10240},{1,129,10240,320},
      {2,1024,13312,2560},{2,1025,13312,2560},
      {3,96,10240,320},{3,129,10240,320},{4,96,10240,320},{4,129,10240,320},{5,96,10240,320},{5,129,10240,320},
      {6,1024,16384,2560},{6,1025,16384,2560}};
    unsigned count=0;for(auto s:shapes)for(unsigned p=0;p<3;++p)for(bool g:{false,true})run(s,p,g,++count);
    if(count!=150||cleanup_failed)throw std::runtime_error("fixture inventory/cleanup failure");
    std::printf("{\"passed\":true,\"cases\":%u,\"performance\":false}\n",count);return 0;
  }catch(const std::exception& e){std::fprintf(stderr,"Fixture failed: %s\n",e.what());return 1;}
}
