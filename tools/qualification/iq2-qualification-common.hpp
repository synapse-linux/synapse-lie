// SPDX-License-Identifier: MIT
// Shared exact original numerical-fixture types, archive and encoded IQ2 oracle.
#ifndef LIE_QUALIFY_IQ2_COMMON_HPP
#define LIE_QUALIFY_IQ2_COMMON_HPP
#include "lie/hip_qwen_routed.h"
#include "iq2_oracle_grid.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <zlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iomanip>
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
static uint32_t read32(const unsigned char*p){uint32_t x;std::memcpy(&x,p,4);return x;}
static float decode(const unsigned char*w,unsigned k){
 const auto*b=w+(k/256)*66;uint16_t d;std::memcpy(&d,b,2);const unsigned group=(k%256)/32,slice=(k%32)/8,j=k%8;
 const uint32_t indices=read32(b+2+group*8),sg=read32(b+6+group*8);const unsigned code=(indices>>(8*slice))&255,seven=(sg>>(7*slice))&127;
 const unsigned signs=seven|((std::popcount(seven)&1)<<7);float magnitude=float((lie_iq2_oracle::grid[code]>>(8*j))&255);if(signs&(1<<j))magnitude=-magnitude;
 const float scale=value(half_bits(value(d)*float(2*(sg>>28)+1)*.125f));return value(half_bits(std::fma(magnitude,scale,0.0f)));
}
static void bytes(gzFile f,const void*p,size_t n){auto*b=static_cast<const unsigned char*>(p);while(n){unsigned k=std::min<size_t>(n,1<<20);need(gzwrite(f,b,k)==int(k),"Archive write");b+=k;n-=k;}}
static void pair(gzFile f,unsigned trial,unsigned slots,unsigned offset,const std::vector<uint32_t>&a,const std::vector<uint32_t>&b){
 uint64_t h[4]={trial,slots,offset,a.size()};bytes(f,h,sizeof(h));for(size_t off=0;off<a.size()*4;off+=16384){size_t n=std::min<size_t>(16384,a.size()*4-off);bytes(f,reinterpret_cast<const unsigned char*>(a.data())+off,n);bytes(f,reinterpret_cast<const unsigned char*>(b.data())+off,n);}
}
constexpr unsigned M=640,K=2560,G=16,Experts=512,XRows=2048,RowBytes=660,Poison=0x7fc1aa55U;
#endif
