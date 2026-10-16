// SPDX-License-Identifier: MIT
// MIT Gufo f783fedb selected vision Lt/BLAS calls, C17 cache/lifetime/policy.
#include "lie/hip_qwen_vision_matrix.h"
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <array>
#include <cstdio>
#include <exception>
#include <new>
#include <string>
#include <type_traits>
namespace {
struct Binding {hipStream_t stream;hipblasHandle_t blas;lie_qwen_vision_matrix_observe observe;void *observer;};
struct Context {Binding binding{};hipblasLtHandle_t handle{};bool available{};};
struct Plan {
    hipblasLtMatmulDesc_t operation{};
    hipblasLtMatrixLayout_t a{},x{},y{};
    hipblasLtMatmulPreference_t preference{};
    hipblasLtMatmulAlgo_t algorithm{};
    bool attempted{};
};
static_assert(std::is_trivially_destructible_v<Context> && std::is_trivially_destructible_v<Plan>);
lie_status fail(lie_error *e,lie_status rc,const char *text){if(e)std::snprintf(e->message,sizeof(e->message),"%s",text);return rc;}
lie_status open(void *storage,void *config,lie_error*) {
    auto *c=new(storage) Context{};c->binding=*static_cast<const Binding*>(config);
    // Original vision constructor treats unavailable Lt as BLAS fallback.
    // Retain any partial handle rather than overwriting it after failure.
    c->available=hipblasLtCreate(&c->handle)==HIPBLAS_STATUS_SUCCESS&&c->handle;
    return LIE_OK;
}
lie_status make_plan(void *context,void *storage,const lie_matrix_plan *key,lie_error *e) {
    auto *c=static_cast<Context*>(context);auto *p=new(storage) Plan{};
    if(key->variant!=LIE_QWEN_VISION_LT||key->storage!=30)
        return fail(e,LIE_INVALID,"Invalid vision Lt plan");
    if(!c->available)return LIE_UNSUPPORTED;
    const int m=key->m,n=key->n,k=key->k;
    const hipblasOperation_t transpose=HIPBLAS_OP_T;
    if(hipblasLtMatmulDescCreate(&p->operation,HIPBLAS_COMPUTE_32F,HIP_R_32F)!=HIPBLAS_STATUS_SUCCESS||
       hipblasLtMatmulDescSetAttribute(p->operation,HIPBLASLT_MATMUL_DESC_TRANSA,&transpose,sizeof(transpose))!=HIPBLAS_STATUS_SUCCESS||
       hipblasLtMatrixLayoutCreate(&p->a,HIP_R_16BF,k,m,k)!=HIPBLAS_STATUS_SUCCESS||
       hipblasLtMatrixLayoutCreate(&p->x,HIP_R_16BF,k,n,k)!=HIPBLAS_STATUS_SUCCESS||
       hipblasLtMatrixLayoutCreate(&p->y,HIP_R_32F,m,n,m)!=HIPBLAS_STATUS_SUCCESS)
        return LIE_UNSUPPORTED;
    if(hipblasLtMatmulPreferenceCreate(&p->preference)!=HIPBLAS_STATUS_SUCCESS)return LIE_UNSUPPORTED;
    constexpr size_t workspace=0;
    const auto preference=hipblasLtMatmulPreferenceSetAttribute(p->preference,
        HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,&workspace,sizeof(workspace));
    std::array<hipblasLtMatmulHeuristicResult_t,LIE_QWEN_VISION_ALGORITHMS> results{};int count=0;
    const auto status=preference==HIPBLAS_STATUS_SUCCESS?
        hipblasLtMatmulAlgoGetHeuristic(c->handle,p->operation,p->a,p->x,p->y,p->y,
            p->preference,results.size(),results.data(),&count):preference;
    if(hipblasLtMatmulPreferenceDestroy(p->preference)!=HIPBLAS_STATUS_SUCCESS)
        return fail(e,LIE_BACKEND_FAILED,"Vision Lt preference close failed");
    p->preference=nullptr;
    if(status!=HIPBLAS_STATUS_SUCCESS||count<=0||count>int(results.size()))return LIE_UNSUPPORTED;
    std::array<lie_qwen_vision_candidate,LIE_QWEN_VISION_ALGORITHMS> candidates{};
    for(int i=0;i<count;++i)candidates[i]={results[i].state==HIPBLAS_STATUS_SUCCESS,results[i].workspaceSize};
    size_t selected=0;
    auto rc=lie_qwen_vision_algorithm(n,m,k,candidates.data(),count,workspace,&selected,e);
    if(rc)return rc;
    p->algorithm=results[selected].algo;
    // Keep the original resolution-time metadata queries, without a C++
    // string owner in the cached numerical plan.
    (void)hipblaslt_ext::getSolutionNameFromAlgo(c->handle,p->algorithm);
    (void)hipblaslt_ext::getKernelNameFromAlgo(c->handle,p->algorithm);
    return LIE_OK;
}
lie_status blas_result(hipblasStatus_t rc,lie_error *e) {
    if(rc==HIPBLAS_STATUS_SUCCESS)return LIE_OK;
    if(e)std::snprintf(e->message,sizeof(e->message),"vision hipBLAS failure: %d",static_cast<int>(rc));
    return LIE_BACKEND_FAILED;
}
lie_status execute(void *context,void *storage,const lie_matrix_plan *key,
    const void *a,const void *x,float *y,lie_error *e) {
    auto *c=static_cast<Context*>(context);const int m=key->m,n=key->n,k=key->k;
    const float one=1.0F,zero=0.0F;auto blas=c->binding.blas;
    if(key->storage!=30)return fail(e,LIE_INVALID,"Invalid vision matrix storage");
    if(key->variant==LIE_QWEN_VISION_BLAS) {
        return blas_result(hipblasGemmEx(blas,HIPBLAS_OP_T,HIPBLAS_OP_N,m,n,k,&one,a,HIP_R_16BF,k,
            x,HIP_R_16BF,k,&zero,y,HIP_R_32F,m,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT),e);
    }
    if(key->variant==LIE_QWEN_VISION_QK||key->variant==LIE_QWEN_VISION_PV) {
        const bool qk=key->variant==LIE_QWEN_VISION_QK;
        const int lda=qk?k:m,ldb=k;
        const int64_t stride_a=int64_t(m)*k;
        const int64_t stride_b=qk?int64_t(m)*k:int64_t(n)*k;
        const int64_t stride_c=int64_t(n)*m;
        return blas_result(hipblasGemmStridedBatchedEx(blas,qk?HIPBLAS_OP_T:HIPBLAS_OP_N,HIPBLAS_OP_N,
            m,n,k,&one,a,HIP_R_16BF,lda,stride_a,x,HIP_R_16BF,ldb,stride_b,&zero,
            y,HIP_R_32F,m,stride_c,LIE_QWEN_VISION_HEADS,HIPBLAS_COMPUTE_32F,HIPBLAS_GEMM_DEFAULT),e);
    }
    auto *p=static_cast<Plan*>(storage);
    if(key->variant!=LIE_QWEN_VISION_LT||!p)return fail(e,LIE_INVALID,"Missing vision Lt plan");
    const bool hit=p->attempted;p->attempted=true;
    if(hipblasLtMatmul(c->handle,p->operation,&one,a,p->a,x,p->x,&zero,y,p->y,y,p->y,
        &p->algorithm,nullptr,0,c->binding.stream)!=HIPBLAS_STATUS_SUCCESS)return LIE_UNSUPPORTED;
    if(c->binding.observe) {
        const auto solution=hipblaslt_ext::getSolutionNameFromAlgo(c->handle,p->algorithm);
        const auto kernel=hipblaslt_ext::getKernelNameFromAlgo(c->handle,p->algorithm);
        const lie_qwen_vision_matrix_trace trace{key->n,key->m,key->k,
            hipblaslt_ext::getIndexFromAlgo(p->algorithm),solution.c_str(),kernel.c_str(),hit};
        c->binding.observe(c->binding.observer,&trace);
    }
    return LIE_OK;
}
lie_status close_plan(void*,void *storage,lie_error *e) {
    auto *p=static_cast<Plan*>(storage);lie_status rc=LIE_OK;
    auto check=[&](auto &handle,auto release,const char *message){if(handle){
        if(release(handle)==HIPBLAS_STATUS_SUCCESS)handle=nullptr;
        else if(rc==LIE_OK)rc=fail(e,LIE_BACKEND_FAILED,message);
    }};
    check(p->preference,hipblasLtMatmulPreferenceDestroy,"Vision preference close failed");
    check(p->a,hipblasLtMatrixLayoutDestroy,"Vision weight layout close failed");
    check(p->x,hipblasLtMatrixLayoutDestroy,"Vision input layout close failed");
    check(p->y,hipblasLtMatrixLayoutDestroy,"Vision output layout close failed");
    check(p->operation,hipblasLtMatmulDescDestroy,"Vision operation close failed");return rc;
}
lie_status close(void *storage,lie_error *e) {
    auto *c=static_cast<Context*>(storage);
    if(c->handle){if(hipblasLtDestroy(c->handle)!=HIPBLAS_STATUS_SUCCESS)return fail(e,LIE_BACKEND_FAILED,"Vision Lt handle close failed");c->handle=nullptr;}
    return LIE_OK;
}
template<class F>lie_status protect(F f,lie_error *e)noexcept {
    try{return f();}catch(const std::exception &x){return fail(e,LIE_BACKEND_FAILED,x.what());}
    catch(...){return fail(e,LIE_BACKEND_FAILED,"Vision matrix operation raised an exception");}
}
lie_status safe_open(void *c,void *s,lie_error *e)noexcept{return protect([&]{return open(c,s,e);},e);}
lie_status safe_plan(void *c,void *p,const lie_matrix_plan *k,lie_error *e)noexcept{return protect([&]{return make_plan(c,p,k,e);},e);}
lie_status safe_execute(void *c,void *p,const lie_matrix_plan *k,const void *a,const void *x,float *y,lie_error *e)noexcept{return protect([&]{return execute(c,p,k,a,x,y,e);},e);}
lie_status safe_close_plan(void *c,void *p,lie_error *e)noexcept{return protect([&]{return close_plan(c,p,e);},e);}
lie_status safe_close(void *c,lie_error *e)noexcept{return protect([&]{return close(c,e);},e);}
}
extern "C" lie_status lie_hip_qwen_vision_matrix_open(void *stream,void *blas,
    lie_qwen_vision_matrix_observe observe,void *observer,
    const lie_matrix_runtime_options *options,lie_matrix_runtime **out,lie_error *e) {
    if(!blas||!out||*out)return fail(e,LIE_INVALID,"Invalid borrowed vision BLAS binding/output");
    Binding binding{static_cast<hipStream_t>(stream),static_cast<hipblasHandle_t>(blas),observe,observer};
    const lie_matrix_operations ops{sizeof(Context),sizeof(Plan),alignof(Context),alignof(Plan),safe_open,safe_plan,safe_execute,safe_close_plan,safe_close};
    return lie_matrix_runtime_open(&ops,&binding,options,out,e);
}
