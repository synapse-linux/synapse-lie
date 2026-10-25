// SPDX-License-Identifier: MIT
// Shared unchanged helpers from the retained Q2 operator qualifier.
#ifndef LIE_QUALIFY_Q2_PROBE_COMMON_HPP
#define LIE_QUALIFY_Q2_PROBE_COMMON_HPP
#include "lie/hip_qwen_routed.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <zlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <chrono>
#include <fstream>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <vector>
static void need(bool v,const char*m){if(!v)throw std::runtime_error(m);}
static void ck(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
struct Device {
 std::vector<void*>buffers;hipStream_t stream=nullptr;hipGraph_t graph=nullptr;hipGraphExec_t replay=nullptr;
 template<class T>T*take(size_t n){void*p=nullptr;ck(hipMalloc(&p,n*sizeof(T)));buffers.push_back(p);return static_cast<T*>(p);}
 bool close(){bool ok=hipDeviceSynchronize()==hipSuccess;if(replay&&hipGraphExecDestroy(replay)!=hipSuccess)ok=false;if(graph&&hipGraphDestroy(graph)!=hipSuccess)ok=false;if(stream&&hipStreamDestroy(stream)!=hipSuccess)ok=false;for(void*p:buffers)if(hipFree(p)!=hipSuccess)ok=false;return ok;}
};
template<class T>static void put(T*d,const std::vector<T>&h){ck(hipMemcpy(d,h.data(),h.size()*sizeof(T),hipMemcpyHostToDevice));}
template<class T>static std::vector<T>get(T*d,size_t n){std::vector<T>v(n);ck(hipMemcpy(v.data(),d,n*sizeof(T),hipMemcpyDeviceToHost));return v;}
static uint32_t word(uint32_t&s){s^=s<<13;s^=s>>17;s^=s<<5;return s;}
static uint16_t half_bits(float x){return std::bit_cast<uint16_t>(__float2half_rn(x));}
static float value(uint16_t x){return __half2float(std::bit_cast<__half>(x));}
static void bytes(gzFile f,const void*p,size_t n){auto*b=static_cast<const unsigned char*>(p);while(n){unsigned k=std::min<size_t>(n,1<<20);need(gzwrite(f,b,k)==int(k),"Archive write");b+=k;n-=k;}}
static void pair(gzFile f,unsigned trial,unsigned slots,const std::vector<uint16_t>&a,const std::vector<uint16_t>&b){
 uint64_t h[4]={trial,slots,0,a.size()};bytes(f,h,sizeof(h));
 auto*x=reinterpret_cast<const unsigned char*>(a.data());auto*y=reinterpret_cast<const unsigned char*>(b.data());
 for(size_t off=0;off<a.size()*2;off+=16384){size_t n=std::min<size_t>(16384,a.size()*2-off);bytes(f,x+off,n);bytes(f,y+off,n);}
}
constexpr unsigned M=2560,K=640,G=16,Experts=512,RowBytes=252;
static float decode(const unsigned char*w,unsigned k){
 const unsigned local=k%256;const auto*b=w+(k/256)*84;
 uint16_t hd,hm;std::memcpy(&hd,b+80,2);std::memcpy(&hm,b+82,2);
 const unsigned sm=b[local/16];float d=value(hd)*float(sm&15),bias=-value(hm)*float(sm>>4);
 const unsigned code=(b[16+(local/128)*32+local%32]>>(2*((local%128)/32)))&3;
 return value(half_bits(std::fma(float(code),d,bias)));
}
#endif
