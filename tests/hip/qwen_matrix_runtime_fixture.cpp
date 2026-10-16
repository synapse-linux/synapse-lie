// SPDX-License-Identifier: MIT
// Original GPU BLAS/Lt/custom routes versus the owned C17 resource/cache owner.
#include "lie/hip_qwen_matrix.h"
#include "fixture_resources.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/blaslt.hpp"
#include "src/models/qwen38_flash_next/kernels/rocm/kernels.hpp"
#include <hip/hip_bfloat16.h>
#include <hip/hip_fp16.h>
#include <hipblas/hipblas.h>
#include <cstring>
#include <string>
#include <vector>
namespace original=gufo::models::qwen38_flash_next::rocm;
using namespace lie::hip_fixture;
struct Shape{unsigned storage,n,m,k;bool direct;};
struct Handles {
  hipblasHandle_t reference{};std::unique_ptr<original::BlasLt> lt;lie_matrix_runtime* owned{};
  ~Handles(){lie_error e{};if(owned&&lie_matrix_runtime_close(&owned,&e)!=LIE_OK){std::fprintf(stderr,"Owned close failed: %s\n",e.message);cleanup_failed=true;}
    lt.reset();if(reference&&hipblasDestroy(reference)!=HIPBLAS_STATUS_SUCCESS)cleanup_failed=true;}
};
static unsigned accepted_cases=0,refused_cases=0;
static void run(Shape s,unsigned pattern,bool capture,unsigned index) {
  const auto [type,n,m,k,direct]=s;const auto element=type==0?4u:2u;
  Buffer dw(std::size_t(m)*k*element),dx(std::size_t(n)*k*element),dr(std::size_t(n)*m*4+32),dc(std::size_t(n)*m*4+32);
  Stream stream;Handles handles;std::string error;lie_error detail{};
  if(hipblasCreate(&handles.reference)!=HIPBLAS_STATUS_SUCCESS||hipblasSetStream(handles.reference,stream.value)!=HIPBLAS_STATUS_SUCCESS)throw std::runtime_error("reference hipBLAS open failed");
  handles.lt=original::BlasLt::Create(stream.value,&error);if(!handles.lt)throw std::runtime_error(error);
  const lie_matrix_runtime_options options{LIE_MATRIX_RUNTIME_ABI,sizeof(lie_matrix_runtime_options),0,{}};
  if(lie_hip_qwen_matrix_open(stream.value,&options,&handles.owned,&detail)!=LIE_OK)throw std::runtime_error(detail.message);
  lie_matrix_plan plan{};if(lie_qwen_blas_plan_make(type,m,n,k,&plan,&detail)!=LIE_OK)throw std::runtime_error(detail.message);
  auto fill=[&](Buffer& d,std::size_t count,unsigned pass){
    std::vector<std::uint8_t> bytes(count*element);std::uint32_t seed=0x73981415u+pass;
    for(std::size_t i=0;i<count;++i){seed=seed*1664525u+1013904223u;float value=pattern?float(int((seed>>16)&2047u)-1024)/2048.0f:0.0f;
      if(type==0)std::memcpy(bytes.data()+i*4,&value,4);
      else if(type==1){__half v=__float2half(value);std::memcpy(bytes.data()+i*2,&v,2);}
      else {hip_bfloat16 v(value);std::memcpy(bytes.data()+i*2,&v,2);}}
    check(hipMemcpy(d.data,bytes.data(),bytes.size(),hipMemcpyHostToDevice));
  };
  auto inputs=[&](unsigned pass){fill(dw,std::size_t(m)*k,pass);fill(dx,std::size_t(n)*k,pass+1);
    check(hipMemset(dr.data,0xa5,std::size_t(n)*m*4+32));check(hipMemset(dc.data,0xa5,std::size_t(n)*m*4+32));};
  auto launch=[&]{
    bool a;lie_status b;
    if(direct){a=original::HcDownBk256F16Gemm(dw.data,static_cast<const __half*>(dx.data),static_cast<float*>(dr.data),n,m,k,stream.value);
      b=lie_hip_qwen_hc_down_bk256_f16(dw.data,dx.data,static_cast<float*>(dc.data),n,m,k,stream.value)?LIE_OK:LIE_BACKEND_FAILED;}
    else {
      if(type==0){const float one=1,zero=0;a=hipblasSgemm(handles.reference,HIPBLAS_OP_T,HIPBLAS_OP_N,m,n,k,&one,static_cast<const float*>(dw.data),k,static_cast<const float*>(dx.data),k,&zero,static_cast<float*>(dr.data),m)==HIPBLAS_STATUS_SUCCESS;}
      else a=handles.lt->Gemm(dw.data,dx.data,static_cast<float*>(dr.data),type==1?HIP_R_16F:HIP_R_16BF,m,n,k,&error);
      b=lie_matrix_runtime_execute(handles.owned,&plan,dw.data,dx.data,static_cast<float*>(dc.data),&detail);
    }
    if(a!=(b==LIE_OK))throw std::runtime_error("original/owned admission differs: "+error+" / "+detail.message);
    return a;
  };
  auto compare=[&](unsigned pass){
    const auto bytes=std::size_t(n)*m*4;std::vector<std::uint8_t> a(bytes+32),b(bytes+32);
    check(hipMemcpy(a.data(),dr.data,a.size(),hipMemcpyDeviceToHost));check(hipMemcpy(b.data(),dc.data,b.size(),hipMemcpyDeviceToHost));
    std::size_t mismatch=0;bool guard=true;for(std::size_t i=0;i<bytes;++i)mismatch+=a[i]!=b[i];
    for(std::size_t i=bytes;i<bytes+32;++i)guard&=a[i]==0xa5&&b[i]==0xa5;
    lie_matrix_runtime_info info{};if(lie_matrix_runtime_inspect(handles.owned,&info,&detail)!=LIE_OK)throw std::runtime_error(detail.message);
    if(info.ready_plans!=(plan.cached&&!direct?1u:0u))throw std::runtime_error("cache plan count differs");
    std::printf("{\"case\":%u,\"pass\":%u,\"storage\":%u,\"rows\":%u,\"m\":%u,\"k\":%u,\"direct\":%s,\"pattern\":%u,\"graph\":%s,\"accepted\":true,\"variant\":%u,\"plans\":%zu,\"hits\":%llu,\"misses\":%llu,\"bytes\":%zu,\"mismatched_bytes\":%zu,\"tail_guard\":%s}\n",index,pass,type,n,m,k,direct?"true":"false",pattern,capture?"true":"false",plan.variant,info.ready_plans,(unsigned long long)info.hits,(unsigned long long)info.misses,bytes,mismatch,guard?"true":"false");std::fflush(stdout);
    if(mismatch||!guard)throw std::runtime_error("matrix output or tail differs");
  };
  inputs(0);
  // Populate the exact shape's library plan before capture, as the selected
  // model warm path does; graph replay must neither create nor evict it.
  if(!launch()){
    ++refused_cases;std::printf("{\"case\":%u,\"storage\":%u,\"rows\":%u,\"m\":%u,\"k\":%u,\"direct\":%s,\"pattern\":%u,\"graph\":%s,\"accepted\":false,\"matched_refusal\":true}\n",index,type,n,m,k,direct?"true":"false",pattern,capture?"true":"false");return;
  }
  ++accepted_cases;check(hipGetLastError());check(hipStreamSynchronize(stream.value));
  if(capture){Graph graph;inputs(0);check(hipStreamBeginCapture(stream.value,hipStreamCaptureModeThreadLocal));
    if(!launch())throw std::runtime_error("cached graph launch refused");check(hipStreamEndCapture(stream.value,&graph.value));check(hipGraphInstantiate(&graph.exec,graph.value,nullptr,nullptr,0));check(hipGraphLaunch(graph.exec,stream.value));check(hipStreamSynchronize(stream.value));compare(0);
    inputs(1);check(hipGraphLaunch(graph.exec,stream.value));check(hipStreamSynchronize(stream.value));compare(1);
  }else compare(0);
}
int main(int argc,char** argv){
  if(lie_hip_qwen_matrix_open(nullptr,nullptr,nullptr,nullptr)!=LIE_INVALID||lie_hip_qwen_hc_down_bk256_f16(nullptr,nullptr,nullptr,96,320,10240,nullptr))return 1;
  if(argc==2&&!std::strcmp(argv[1],"--build-info")){std::puts("{\"fixture\":\"qwen-matrix-runtime-v1\",\"target\":\"gfx1151\",\"cases\":80,\"performance\":false}");return 0;}
  if(argc!=1)return 2;
  try{
    hipDeviceProp_t p{};check(hipGetDeviceProperties(&p,0));if(std::string(p.gcnArchName).find("gfx1151")!=0)throw std::runtime_error("requires gfx1151");
    const Shape shapes[]={{0,1,65,32,false},{0,96,96,2560,false},{0,129,513,2560,false},
      {1,8,64,320,false},{1,64,64,320,false},{1,129,65,160,false},
      {30,8,64,320,false},{30,64,64,320,false},{30,129,65,160,false},{30,96,96,2560,false},
      {1,1,96,2560,false},{1,96,96,2560,false},{1,129,513,2560,false},
      {1,96,10240,320,false},{1,129,10240,320,false},{1,2049,320,10240,false},
      {1,96,320,10240,false},{1,129,320,10240,false},{1,2048,320,10240,false},{1,8192,320,10240,true}};
    unsigned count=0;for(auto s:shapes)for(unsigned pattern=0;pattern<2;++pattern)for(bool graph:{false,true})run(s,pattern,graph,++count);
    if(count!=80||accepted_cases<40||cleanup_failed)throw std::runtime_error("matrix fixture inventory/close failure");
    std::printf("{\"passed\":true,\"cases\":%u,\"accepted_cases\":%u,\"matched_refusals\":%u,\"performance\":false}\n",count,accepted_cases,refused_cases);return 0;
  }catch(const std::exception& e){std::fprintf(stderr,"Fixture failed: %s\n",e.what());return 1;}
}
