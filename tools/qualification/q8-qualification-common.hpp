// SPDX-License-Identifier: MIT
// Shared synthetic Q8 fixture lifecycle and unchanged encoded FP64 oracle.
// No original-weight CPU inference or numerical kernel is implemented here.
#pragma once
#include <hip/hip_runtime_api.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <vector>
static void check(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
static void require(bool b,const char*s){if(!b)throw std::runtime_error(s);}
struct Weight {uint16_t d;int8_t q[32];};
struct alignas(4) Input {uint16_t ds[2];int8_t q[32];};
static_assert(sizeof(Weight)==34&&sizeof(Input)==36);
struct Owned {
 std::vector<void*>buffers;hipStream_t stream=nullptr;
 std::vector<hipGraph_t>graphs;std::vector<hipGraphExec_t>execs;std::vector<hipEvent_t>events;
 template<class T>T*take(size_t n){void*p=nullptr;check(hipMalloc(&p,n*sizeof(T)));buffers.push_back(p);return static_cast<T*>(p);}
 bool close(){bool ok=hipDeviceSynchronize()==hipSuccess;
  for(auto e:events)if(hipEventDestroy(e)!=hipSuccess)ok=false;
  for(auto e:execs)if(hipGraphExecDestroy(e)!=hipSuccess)ok=false;
  for(auto g:graphs)if(hipGraphDestroy(g)!=hipSuccess)ok=false;
  if(stream&&hipStreamDestroy(stream)!=hipSuccess)ok=false;
  for(auto p:buffers)if(hipFree(p)!=hipSuccess)ok=false;return ok;}
};
static uint32_t rng(uint32_t&x){x^=x<<13;x^=x>>17;x^=x<<5;return x;}
static double half(uint16_t h){const unsigned e=(h>>10)&31,f=h&1023;double v=e?std::ldexp(1.0+f/1024.0,int(e)-15):std::ldexp(double(f),-24);return h&0x8000?-v:v;}
template<class T>static void put(T*d,const std::vector<T>&v){check(hipMemcpy(d,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));}
template<class T>static std::vector<T>get(const T*d,size_t n){std::vector<T>v(n);check(hipMemcpy(v.data(),d,n*sizeof(T),hipMemcpyDeviceToHost));return v;}
template<class T>static bool unchanged(const T*d,const std::vector<T>&v){auto x=get(d,v.size());return std::memcmp(x.data(),v.data(),v.size()*sizeof(T))==0;}
static uint64_t diff(const std::vector<float>&a,const std::vector<float>&b){require(a.size()==b.size(),"Span mismatch");uint64_t n=0;for(size_t i=0;i<a.size();++i)n+=std::bit_cast<uint32_t>(a[i])!=std::bit_cast<uint32_t>(b[i]);return n;}
static uint64_t oracle(const std::vector<Weight>&w,const std::vector<Input>&x,const std::vector<float>&out,unsigned n,unsigned m,unsigned k,size_t g,double&maximum){uint64_t bad=0;const unsigned stride=(k+511)/512*16;
 for(unsigned t=0;t<n;++t)for(unsigned r:{0u,1u<m?1u:0u,m/2,m-1}){
  double sum=0,abs=0;
  for(unsigned b=0;b<k/32;++b){const auto&a=w[g+size_t(r)*(k/32)+b];const auto&v=x[g+t*stride+b];double scale=half(a.d)*half(v.ds[0]);
   for(unsigned j=0;j<32;++j){double p=scale*int(a.q[j])*int(v.q[j]);sum+=p;abs+=std::abs(p);}}
  double error=std::abs(double(out[g+t*m+r])-sum);maximum=std::max(maximum,error);bad+=!std::isfinite(error)||error>abs*1e-5+1e-9;
 }return bad;}
