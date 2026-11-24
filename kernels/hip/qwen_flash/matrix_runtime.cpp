// SPDX-License-Identifier: MIT
// Selected Gufo hipBLAS/Lt operations; C17 owns storage/cache/lifetime.
#include "lie/hip_qwen_matrix.h"
#include "lie/hip_qwen_f16_projection.h"
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <array>
#include <cstddef>
#include <cstdio>
#include <new>
#include <type_traits>
#if defined(LIE_QWEN_F32_STACK_TILED_DIAGNOSTIC) && LIE_QWEN_F32_STACK_TILED_DIAGNOSTIC
#include "lie/hip_qwen_f32_projection.h"
#include <cstring>
#endif
namespace {
struct Context {hipblasHandle_t blas{};hipblasLtHandle_t lt{};hipStream_t stream{};
#if defined(LIE_QWEN_F32_STACK_TILED_DIAGNOSTIC) && LIE_QWEN_F32_STACK_TILED_DIAGNOSTIC
  bool f32_stack_tiled{};
#endif
};
struct Plan {
  hipblasLtMatmulDesc_t operation{};
  hipblasLtMatrixLayout_t weights{},input{},output{};
  hipblasLtMatmulPreference_t preference{};
  hipblasLtMatmulAlgo_t algorithm{};
};
static_assert(alignof(Context)<=alignof(std::max_align_t));
static_assert(alignof(Plan)<=alignof(std::max_align_t));
static_assert(std::is_trivially_destructible_v<Context> && std::is_trivially_destructible_v<Plan>);
lie_status fail(lie_error* e,const char* message){if(e)std::snprintf(e->message,sizeof(e->message),"%s",message);return LIE_BACKEND_FAILED;}
lie_status open(void* storage,void* stream,lie_error* e) {
  auto* c=new(storage) Context{};c->stream=static_cast<hipStream_t>(stream);
  if(hipblasCreate(&c->blas)!=HIPBLAS_STATUS_SUCCESS||hipblasSetStream(c->blas,c->stream)!=HIPBLAS_STATUS_SUCCESS)
    return fail(e,"hipblasCreate failed");
  if(hipblasLtCreate(&c->lt)!=HIPBLAS_STATUS_SUCCESS)return fail(e,"hipblasLtCreate failed");
#if defined(LIE_QWEN_F32_STACK_TILED_DIAGNOSTIC) && LIE_QWEN_F32_STACK_TILED_DIAGNOSTIC
  int device=0;hipDeviceProp_t properties{};
  if(hipGetDevice(&device)!=hipSuccess||hipGetDeviceProperties(&properties,device)!=hipSuccess)
    return fail(e,"F32 diagnostic target query failed");
  c->f32_stack_tiled=std::strncmp(properties.gcnArchName,"gfx1151",7)==0&&
    (properties.gcnArchName[7]=='\0'||properties.gcnArchName[7]==':');
#endif
  return LIE_OK;
}
bool selected(const lie_matrix_plan& key) {
  lie_matrix_plan expected{};
  return lie_qwen_blas_plan_make(key.storage,key.m,key.n,key.k,&expected,nullptr)==LIE_OK&&
    key.variant==expected.variant&&key.cached==expected.cached;
}
lie_status make_plan(void* context,void* storage,const lie_matrix_plan* key,lie_error* e) {
  auto* c=static_cast<Context*>(context);auto* p=new(storage) Plan{};
  if(!selected(*key)||key->variant!=LIE_QWEN_BLAS_LT)return fail(e,"Invalid selected hipBLASLt shape");
  const auto type=key->storage==30?HIP_R_16BF:HIP_R_16F;
  const int m=key->m,n=key->n,k=key->k;
  const hipblasOperation_t transpose=HIPBLAS_OP_T,normal=HIPBLAS_OP_N;
  if(hipblasLtMatmulDescCreate(&p->operation,HIPBLAS_COMPUTE_32F,HIP_R_32F)!=HIPBLAS_STATUS_SUCCESS||
    hipblasLtMatmulDescSetAttribute(p->operation,HIPBLASLT_MATMUL_DESC_TRANSA,&transpose,sizeof(transpose))!=HIPBLAS_STATUS_SUCCESS||
    hipblasLtMatmulDescSetAttribute(p->operation,HIPBLASLT_MATMUL_DESC_TRANSB,&normal,sizeof(normal))!=HIPBLAS_STATUS_SUCCESS||
    hipblasLtMatrixLayoutCreate(&p->weights,type,k,m,k)!=HIPBLAS_STATUS_SUCCESS||
    hipblasLtMatrixLayoutCreate(&p->input,type,k,n,k)!=HIPBLAS_STATUS_SUCCESS||
    hipblasLtMatrixLayoutCreate(&p->output,HIP_R_32F,m,n,m)!=HIPBLAS_STATUS_SUCCESS)
    return fail(e,"hipBLASLt descriptor creation failed");
  const float one=1.0F,zero=0.0F;
  const auto usable=[&](hipblasLtMatmulAlgo_t& algorithm){
    std::size_t workspace=0;
    return hipblaslt_ext::matmulIsAlgoSupported(c->lt,p->operation,&one,p->weights,p->input,&zero,
      p->output,p->output,algorithm,workspace)==HIPBLAS_STATUS_SUCCESS&&workspace==0;
  };
  if(hipblasLtMatmulPreferenceCreate(&p->preference)!=HIPBLAS_STATUS_SUCCESS)
    return fail(e,"hipBLASLt preference creation failed");
  constexpr std::size_t workspace=0;
  if(hipblasLtMatmulPreferenceSetAttribute(p->preference,HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
    &workspace,sizeof(workspace))!=HIPBLAS_STATUS_SUCCESS)return fail(e,"hipBLASLt preference configuration failed");
  std::array<hipblasLtMatmulHeuristicResult_t,16> candidates{};int count=0;
  const auto status=hipblasLtMatmulAlgoGetHeuristic(c->lt,p->operation,p->weights,p->input,p->output,
    p->output,p->preference,candidates.size(),candidates.data(),&count);
  if(hipblasLtMatmulPreferenceDestroy(p->preference)!=HIPBLAS_STATUS_SUCCESS)return fail(e,"hipBLASLt preference close failed");
  p->preference=nullptr;
  // The old preferred7526 branch is unreachable: its exact HC shape has
  // already resolved to BK256. No change to the first usable zero-workspace
  // library candidate for every actually cached shape; no trial GEMMs.
  if(status==HIPBLAS_STATUS_SUCCESS)for(int i=0;i<count;++i)
    if(candidates[i].state==HIPBLAS_STATUS_SUCCESS&&candidates[i].workspaceSize==0&&usable(candidates[i].algo)){
      p->algorithm=candidates[i].algo;return LIE_OK;
    }
  return fail(e,"no workspace-free hipBLASLt kernel for the GEMM shape");
}
lie_status execute(void* context,void* storage,const lie_matrix_plan* key,const void* weights,
    const void* input,float* out,lie_error* e) {
  auto* c=static_cast<Context*>(context);const int m=key->m,n=key->n,k=key->k;
  if(!selected(*key))return fail(e,"Invalid selected matrix implementation");
  const float one=1.0F,zero=0.0F;
  if(key->variant==LIE_QWEN_BLAS_F32){
#if defined(LIE_QWEN_F32_STACK_TILED_DIAGNOSTIC) && LIE_QWEN_F32_STACK_TILED_DIAGNOSTIC
    if(c->f32_stack_tiled&&n==2048&&k==2560&&(m==96||m==513)) {
      const lie_qwen_f32_projection_binding binding{
        static_cast<const float*>(weights),static_cast<const float*>(input),out,
        std::size_t(m)*k*sizeof(float),std::size_t(n)*k*sizeof(float),
        std::size_t(n)*m*sizeof(float),key->storage,key->n,key->m,key->k};
      if(!lie_hip_qwen_f32_stack_tiled(&binding,c->stream))
        return fail(e,"Original F32 tiled projection failed");
      return LIE_OK;
    }
#endif
    if(hipblasSgemm(c->blas,HIPBLAS_OP_T,HIPBLAS_OP_N,m,n,k,&one,static_cast<const float*>(weights),
      k,static_cast<const float*>(input),k,&zero,out,m)!=HIPBLAS_STATUS_SUCCESS)return fail(e,"hipBLAS GEMM failed");
  }else if(key->variant==LIE_QWEN_BLAS_HALF){
    if(!lie_hip_qwen_unquantized_f16(weights,input,out,n,m,k,c->stream))return fail(e,"raw-half GEMM failed");
  }else if(key->variant==LIE_QWEN_BLAS_HC_BK256){
    if(!lie_hip_qwen_hc_down_bk256_f16(weights,input,out,n,m,k,c->stream))return fail(e,"HC BK256 GEMM failed");
  }else {
    auto* p=static_cast<Plan*>(storage);if(!p)return fail(e,"Missing matrix plan");
    if(hipblasLtMatmul(c->lt,p->operation,&one,weights,p->weights,input,p->input,&zero,out,p->output,
      out,p->output,&p->algorithm,nullptr,0,c->stream)!=HIPBLAS_STATUS_SUCCESS)return fail(e,"hipBLASLt GEMM failed");
  }
  return LIE_OK;
}
lie_status close_plan(void*,void* storage,lie_error* e) {
  auto* p=static_cast<Plan*>(storage);lie_status rc=LIE_OK;
  auto check=[&](auto& value,auto release,const char* name){if(value){
    if(release(value)==HIPBLAS_STATUS_SUCCESS)value=nullptr;else if(rc==LIE_OK)rc=fail(e,name);}};
  check(p->preference,hipblasLtMatmulPreferenceDestroy,"hipBLASLt preference close failed");
  check(p->output,hipblasLtMatrixLayoutDestroy,"hipBLASLt output layout close failed");
  check(p->input,hipblasLtMatrixLayoutDestroy,"hipBLASLt input layout close failed");
  check(p->weights,hipblasLtMatrixLayoutDestroy,"hipBLASLt weight layout close failed");
  check(p->operation,hipblasLtMatmulDescDestroy,"hipBLASLt operation close failed");
  return rc;
}
lie_status close(void* storage,lie_error* e) {
  auto* c=static_cast<Context*>(storage);lie_status rc=LIE_OK;
  if(c->lt){if(hipblasLtDestroy(c->lt)==HIPBLAS_STATUS_SUCCESS)c->lt=nullptr;else rc=fail(e,"hipBLASLt handle close failed");}
  if(c->blas){if(hipblasDestroy(c->blas)==HIPBLAS_STATUS_SUCCESS)c->blas=nullptr;else if(rc==LIE_OK)rc=fail(e,"hipBLAS handle close failed");}
  return rc;
}
template<class F> lie_status protect(F f,lie_error* e) noexcept {
  try{return f();}catch(...){return fail(e,"Matrix vendor operation raised an exception");}
}
lie_status safe_open(void* c,void* s,lie_error* e) noexcept{return protect([&]{return open(c,s,e);},e);}
lie_status safe_plan(void* c,void* p,const lie_matrix_plan* k,lie_error* e) noexcept{return protect([&]{return make_plan(c,p,k,e);},e);}
lie_status safe_execute(void* c,void* p,const lie_matrix_plan* k,const void* w,const void* x,float* y,lie_error* e) noexcept{return protect([&]{return execute(c,p,k,w,x,y,e);},e);}
lie_status safe_close_plan(void* c,void* p,lie_error* e) noexcept{return protect([&]{return close_plan(c,p,e);},e);}
lie_status safe_close(void* c,lie_error* e) noexcept{return protect([&]{return close(c,e);},e);}
}
extern "C" lie_status lie_hip_qwen_matrix_open(void* stream,const lie_matrix_runtime_options* options,
    lie_matrix_runtime** out,lie_error* e) {
  const lie_matrix_operations ops{sizeof(Context),sizeof(Plan),alignof(Context),alignof(Plan),safe_open,safe_plan,safe_execute,safe_close_plan,safe_close};
  return lie_matrix_runtime_open(&ops,stream,options,out,e);
}
