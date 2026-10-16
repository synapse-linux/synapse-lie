// SPDX-License-Identifier: MIT
// Exact original heuristic and actual owned SDK bridge with fake CPU handles.
#include "lie/hip_qwen_vision_matrix.h"
#include "lie/qwen_blas.h"
#include <hipblaslt/hipblaslt.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <limits>
#include <memory>
#include <ranges>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
static void require(bool ok,const char *why){if(!ok)throw std::runtime_error(why);}
static_assert(int(LIE_QWEN_VISION_LT)!=int(LIE_QWEN_BLAS_LT));
struct Call {
 char kind;int m,n,k,lda,ldb,ldc,heads;int64_t sa,sb,sc;
 hipblasOperation_t op_a,op_b;const void *a,*x;void *y;int algorithm;
};
struct SDK {
 std::set<void*> handles,operations,layouts,preferences;
 std::vector<hipblasLtMatmulHeuristicResult_t> candidates;
 std::vector<Call> calls;size_t queries=0;
 char failure=0;bool partial=false,query_error=false;
 ~SDK(){if(!handles.empty()||!operations.empty()||!layouts.empty()||!preferences.empty())std::abort();}
 bool fail(char c)const{return failure==c;}
};
static SDK *sdk=nullptr;
template<class T>static int take(T **out,std::set<void*> &set,char op){if(sdk->fail(op)&&!sdk->partial)return 7;auto *p=new T{};set.insert(p);*out=p;return sdk->fail(op)?7:0;}
template<class T>static int drop(T *p,std::set<void*> &set,char op){require(set.contains(p),"unknown/double vendor release");if(sdk->fail(op))return 7;set.erase(p);delete p;return 0;}
hipblasStatus_t hipblasLtCreate(hipblasLtHandle_t *out){return take(out,sdk->handles,'H');}
hipblasStatus_t hipblasLtDestroy(hipblasLtHandle_t p){return drop(p,sdk->handles,'h');}
hipblasStatus_t hipblasLtMatmulDescCreate(hipblasLtMatmulDesc_t *out,hipblasComputeType_t compute,hipDataType type){require(compute==HIPBLAS_COMPUTE_32F&&type==HIP_R_32F,"operation compute/scalar type changed");return take(out,sdk->operations,'O');}
hipblasStatus_t hipblasLtMatmulDescSetAttribute(hipblasLtMatmulDesc_t p,int attribute,const void *v,size_t n){require(attribute==HIPBLASLT_MATMUL_DESC_TRANSA&&n==sizeof(hipblasOperation_t),"operation attribute changed");p->transpose=*static_cast<const hipblasOperation_t*>(v);return sdk->fail('T')?7:0;}
hipblasStatus_t hipblasLtMatmulDescDestroy(hipblasLtMatmulDesc_t p){return drop(p,sdk->operations,'o');}
hipblasStatus_t hipblasLtMatrixLayoutCreate(hipblasLtMatrixLayout_t *out,hipDataType type,uint64_t rows,uint64_t cols,int64_t leading){int rc=take(out,sdk->layouts,'L');if(!rc||sdk->partial)**out={type,rows,cols,leading};return rc;}
hipblasStatus_t hipblasLtMatrixLayoutDestroy(hipblasLtMatrixLayout_t p){return drop(p,sdk->layouts,'l');}
hipblasStatus_t hipblasLtMatmulPreferenceCreate(hipblasLtMatmulPreference_t *out){return take(out,sdk->preferences,'P');}
hipblasStatus_t hipblasLtMatmulPreferenceSetAttribute(hipblasLtMatmulPreference_t p,int attribute,const void *v,size_t n){require(attribute==HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES&&n==sizeof(size_t),"preference attribute changed");p->workspace=*static_cast<const size_t*>(v);return sdk->fail('W')?7:0;}
hipblasStatus_t hipblasLtMatmulPreferenceDestroy(hipblasLtMatmulPreference_t p){return drop(p,sdk->preferences,'p');}
hipblasStatus_t hipblasLtMatmulAlgoGetHeuristic(hipblasLtHandle_t,hipblasLtMatmulDesc_t,
 hipblasLtMatrixLayout_t,hipblasLtMatrixLayout_t,hipblasLtMatrixLayout_t,hipblasLtMatrixLayout_t,
 hipblasLtMatmulPreference_t preference,int count,hipblasLtMatmulHeuristicResult_t *out,int *actual){
 require(count==16,"candidate limit changed");++sdk->queries;
 if(sdk->query_error)return 7;
 require(sdk->candidates.size()<=size_t(count),"fake candidate overflow");
 std::copy(sdk->candidates.begin(),sdk->candidates.end(),out);*actual=static_cast<int>(sdk->candidates.size());
 (void)preference;return 0;
}
static void scalar(const void *one,const void *zero){require(*static_cast<const float*>(one)==1.0F&&*static_cast<const float*>(zero)==0.0F,"alpha/beta changed");}
hipblasStatus_t hipblasLtMatmul(hipblasLtHandle_t,hipblasLtMatmulDesc_t op,const void *one,
 const void *a,hipblasLtMatrixLayout_t la,const void *x,hipblasLtMatrixLayout_t lx,const void *zero,
 const void*,hipblasLtMatrixLayout_t lc,void *y,hipblasLtMatrixLayout_t ly,
 const hipblasLtMatmulAlgo_t *algorithm,void *workspace,size_t bytes,hipStream_t){
 scalar(one,zero);require(!workspace&&!bytes&&op->transpose==HIPBLAS_OP_T,"Lt workspace/transpose changed");
 require(la->type==HIP_R_16BF&&lx->type==HIP_R_16BF&&ly->type==HIP_R_32F&&ly==lc,"Lt input/output types changed");
 require(la->rows==lx->rows&&la->rows==uint64_t(la->leading)&&lx->rows==uint64_t(lx->leading)&&ly->rows==la->cols&&ly->cols==lx->cols&&ly->rows==uint64_t(ly->leading),"Lt layout changed");
 sdk->calls.push_back({'M',int(la->cols),int(lx->cols),int(la->rows),int(la->leading),int(lx->leading),int(ly->leading),1,0,0,0,HIPBLAS_OP_T,HIPBLAS_OP_N,a,x,y,algorithm->index});
 return sdk->fail('M')?7:0;
}
hipblasStatus_t hipblasGemmEx(hipblasHandle_t,hipblasOperation_t oa,hipblasOperation_t ob,
 int m,int n,int k,const void *one,const void *a,hipDataType ta,int lda,const void *x,hipDataType tx,int ldb,
 const void *zero,void *y,hipDataType ty,int ldc,hipblasComputeType_t compute,hipblasGemmAlgo_t algorithm){
 scalar(one,zero);require(ta==HIP_R_16BF&&tx==HIP_R_16BF&&ty==HIP_R_32F&&compute==HIPBLAS_COMPUTE_32F&&algorithm==HIPBLAS_GEMM_DEFAULT,"BLAS types/compute changed");
 sdk->calls.push_back({'B',m,n,k,lda,ldb,ldc,1,0,0,0,oa,ob,a,x,y,0});return sdk->fail('B')?7:0;
}
hipblasStatus_t hipblasGemmStridedBatchedEx(hipblasHandle_t,hipblasOperation_t oa,hipblasOperation_t ob,
 int m,int n,int k,const void *one,const void *a,hipDataType ta,int lda,int64_t sa,const void *x,hipDataType tx,int ldb,int64_t sb,
 const void *zero,void *y,hipDataType ty,int ldc,int64_t sc,int heads,hipblasComputeType_t compute,hipblasGemmAlgo_t algorithm){
 scalar(one,zero);require(ta==HIP_R_16BF&&tx==HIP_R_16BF&&ty==HIP_R_32F&&compute==HIPBLAS_COMPUTE_32F&&algorithm==HIPBLAS_GEMM_DEFAULT,"strided types/compute changed");
 sdk->calls.push_back({'S',m,n,k,lda,ldb,ldc,heads,sa,sb,sc,oa,ob,a,x,y,0});return sdk->fail('S')?7:0;
}
namespace original {
struct HipblasLtPlan{size_t batch_size=0,m=0,k=0;hipblasLtMatmulDesc_t operation=nullptr;hipblasLtMatrixLayout_t a_layout=nullptr,x_layout=nullptr,y_layout=nullptr;hipblasLtMatmulAlgo_t algorithm{};size_t workspace_bytes=0;};
#include "reference/vision_matrix_heuristic_original.inc"
}
static std::vector<hipblasLtMatmulHeuristicResult_t> candidates(size_t n,unsigned pattern){
 std::vector<hipblasLtMatmulHeuristicResult_t> c(n);
 for(size_t i=0;i<n;++i)c[i]={{int(i)+(pattern%2?-200:100)},(pattern+i)%5==0?size_t(4096):0,((pattern*7+i*3)%4==0)?7:0};
 return c;
}
static size_t oracle(){
 SDK s;sdk=&s;size_t cases=0;
 for(uint32_t rows:{1u,64u,127u,128u,255u,256u,1024u})for(uint32_t m:{64u,1024u,1152u,4304u,4608u,5120u})for(uint32_t k:{72u,384u,1152u,4304u,4608u})for(size_t n=1;n<=16;++n)for(unsigned pattern=0;pattern<8;++pattern){
  s.candidates=candidates(n,pattern);original::HipblasLtPlan plan;plan.batch_size=rows;plan.m=m;plan.k=k;
  const bool a=original::SelectHeuristicAlgorithm(nullptr,plan,0);
  std::vector<lie_qwen_vision_candidate> converted;for(auto &c:s.candidates)converted.push_back({c.state==0,c.workspaceSize});
  size_t choice=99;auto rc=lie_qwen_vision_algorithm(rows,m,k,converted.data(),converted.size(),0,&choice,nullptr);
  require(a==(rc==LIE_OK),"original candidate availability changed");if(a)require(plan.algorithm.index==s.candidates[choice].algo.index,"original preferred/fallback rank changed");else require(choice==99,"unsupported selection changed output");++cases;
 }
 size_t choice=99;require(lie_qwen_vision_algorithm(1,1,1,nullptr,0,0,&choice,nullptr)==LIE_UNSUPPORTED&&choice==99,"empty candidates accepted");sdk=nullptr;return cases;
}
struct Trace{std::vector<bool> hits;std::vector<int> algorithms;};
static void observe(void *v,const lie_qwen_vision_matrix_trace *t){auto &trace=*static_cast<Trace*>(v);require(std::string(t->solution_name)=="solution"+std::to_string(t->algorithm_index)&&std::string(t->kernel_name)=="kernel"+std::to_string(t->algorithm_index),"diagnostic name changed");trace.hits.push_back(t->cache_hit);trace.algorithms.push_back(t->algorithm_index);}
static lie_matrix_runtime *open(SDK &s,Trace *trace=nullptr){sdk=&s;lie_matrix_runtime *r=nullptr;lie_matrix_runtime_options opt{LIE_MATRIX_RUNTIME_ABI,sizeof(lie_matrix_runtime_options),0,{}};require(lie_hip_qwen_vision_matrix_open(nullptr,reinterpret_cast<void*>(uintptr_t(1)),trace?observe:nullptr,trace,&opt,&r,nullptr)==LIE_OK,"vision matrix open failed");return r;}
static void close(lie_matrix_runtime *&r){require(lie_matrix_runtime_close(&r,nullptr)==LIE_OK&&!r,"vision matrix close failed");}
static void runtime(){
 SDK s;s.candidates=candidates(16,3);Trace trace;auto *r=open(s,&trace);float a=0,x=0,y=0;
 require(lie_qwen_vision_gemm(r,&a,&x,&y,256,1152,1152,nullptr)==LIE_OK,"first projection");
 require(lie_qwen_vision_gemm(r,&a,&x,&y,256,1152,1152,nullptr)==LIE_OK&&s.queries==1,"cached shape recreated");
 require(trace.hits==std::vector<bool>{false,true},"cache-hit telemetry changed");
 const lie_matrix_plan wrong_domain{LIE_QWEN_BLAS_LT,30,1152,256,1152,true};
 const auto queries=s.queries;
 require(lie_matrix_runtime_execute(r,&wrong_domain,&a,&x,&y,nullptr)==LIE_INVALID&&s.queries==queries,"text variant reached vision backend");
 for(uint32_t count:{4u,256u,1024u,4096u,65536u})for(uint32_t rows:{1u,17u,64u,128u}){
  if(rows>count)continue;
  require(lie_qwen_vision_attention_qk(r,&a,&x,&y,count,rows,nullptr)==LIE_OK,"QK submission");auto q=s.calls.back();
  require(q.m==int(count)&&q.n==int(rows)&&q.k==72&&q.lda==72&&q.ldb==72&&q.ldc==int(count)&&q.heads==16&&q.sa==int64_t(count)*72&&q.sb==int64_t(count)*72&&q.sc==int64_t(rows)*count&&q.op_a==HIPBLAS_OP_T&&q.op_b==HIPBLAS_OP_N&&q.a==&a&&q.x==&x&&q.y==&y,"QK geometry/strides changed");
  require(lie_qwen_vision_attention_pv(r,&a,&x,&y,count,rows,nullptr)==LIE_OK,"PV submission");auto p=s.calls.back();
  require(p.m==72&&p.n==int(rows)&&p.k==int(count)&&p.lda==72&&p.ldb==int(count)&&p.ldc==72&&p.heads==16&&p.sa==int64_t(count)*72&&p.sb==int64_t(rows)*count&&p.sc==int64_t(rows)*72&&p.op_a==HIPBLAS_OP_N&&p.op_b==HIPBLAS_OP_N,"PV geometry/strides changed");
 }
 const auto count=s.calls.size();
 require(lie_qwen_vision_attention_qk(r,&a,&x,&y,4,17,nullptr)==LIE_INVALID&&lie_qwen_vision_attention_pv(r,&a,&x,&y,4,17,nullptr)==LIE_INVALID&&s.calls.size()==count,"invalid tile reached vendor");
 close(r);sdk=nullptr;
}
static void failures(){
 float a=0,x=0,y=0;
 for(char failure:{'H','O','T','L','P','W','M'})for(bool partial:{false,true}){
  SDK s;s.candidates=candidates(16,3);s.failure=failure;s.partial=partial;auto *r=open(s);lie_error e{};
  require(lie_qwen_vision_gemm(r,&a,&x,&y,256,1152,1152,&e)==LIE_OK&&s.calls.back().kind=='B'&&!e.message[0],"original BLAS fallback missing");s.failure=0;close(r);
 }
 {
  SDK s;s.candidates.clear();auto *r=open(s);require(lie_qwen_vision_gemm(r,&a,&x,&y,256,1152,1152,nullptr)==LIE_OK&&s.calls.back().kind=='B',"empty heuristic did not fallback");close(r);
 }
 for(char failure:{'p','l','o','h'}){
  SDK s;s.candidates=candidates(16,3);auto *r=open(s);
  if(failure=='p'){s.failure='p';require(lie_qwen_vision_gemm(r,&a,&x,&y,256,1152,1152,nullptr)==LIE_BACKEND_FAILED&&s.calls.empty(),"failed preference close still executed");}
  else {require(lie_qwen_vision_gemm(r,&a,&x,&y,256,1152,1152,nullptr)==LIE_OK,"close fault setup");s.failure=failure;}
  require(lie_matrix_runtime_close(&r,nullptr)==LIE_BACKEND_FAILED&&r,"failed close discarded root");size_t count=s.calls.size();require(lie_qwen_vision_gemm(r,&a,&x,&y,256,1152,1152,nullptr)==LIE_BACKEND_FAILED&&s.calls.size()==count,"closing root accepts work");s.failure=0;close(r);
 }
 {
  SDK s;auto *r=open(s);s.failure='B';lie_error e{};require(lie_qwen_vision_gemm(r,&a,&x,&y,256,1152,1152,&e)==LIE_BACKEND_FAILED&&std::string(e.message)=="vision hipBLAS failure: 7","vendor failure code lost");s.failure=0;close(r);
 }
 sdk=nullptr;
}
int main(){try{auto n=oracle();runtime();failures();std::cout<<"Original heuristic comparisons: "<<n<<"; actual owned fake-SDK lifetime/fallback/QK/PV fixtures passed. CPU only.\n";return 0;}catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}}
