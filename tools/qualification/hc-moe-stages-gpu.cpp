// SPDX-License-Identifier: MIT
// Private phase markers over the complete selected-parent numerical fixture.
#include "hc-moe-stage-probe.h"
#include "hc-moe-register-even-probe.h"
#include <hip/hip_runtime.h>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>

static void stage_open(const char*);
static void stage_reset(hipStream_t);
static void stage_retain(unsigned,unsigned,unsigned);
static void stage_finish();
static void stage_abort();
static uint64_t* stage_pointer();
static bool stage_enqueue(const lie_hmn_binding*,bool,void*);

// The existing checker binds all original 16 values. The private candidate
// has one additional explicit stamp pointer, checked below before instantiation.
#include "hc-moe-stage-graph.inc"

#define lie_qualify_hc_moe_register_even stage_enqueue
#define lie_qualify_hc_moe_register_even_kernel lie_qualify_hc_moe_stages_kernel
#define LIE_HMN_FIXTURE_OPERATOR "hc-moe-stages"
#define LIE_HMN_TIMING_FIELD "instrumented"
#define LIE_HMN_VALIDATE_GRAPH validate_stage_graph
#define LIE_HMN_STAGE_OPEN stage_open
#define LIE_HMN_STAGE_RESET stage_reset
#define LIE_HMN_STAGE_RETAIN stage_retain
#define LIE_HMN_STAGE_FINISH stage_finish
#define LIE_HMN_STAGE_ABORT stage_abort
#include "hc-moe-register-even-gpu.cpp"

static void check(hipError_t e){hip(e);}
// Capture::retain synchronizes this actual stream before the host copy. No
// synchronization is added inside a kernel or a complete-operator timing event.
static hipStream_t stage_stream{};
template<class T>static std::vector<T> get(const T* p,std::size_t n){
 std::vector<T> v(n);
 hip(hipMemcpyAsync(v.data(),p,n*sizeof(T),hipMemcpyDeviceToHost,stage_stream));
 hip(hipStreamSynchronize(stage_stream));
 return v;
}
#include "hc-moe-stage-capture.hpp"
struct StageOwner {
 Device device;
 HcMoeStageCapture capture;
 uint64_t* stamps=nullptr;
 explicit StageOwner(const char* path){
  stamps=static_cast<uint64_t*>(device.take((LIE_HMS_WORDS+32)*sizeof(uint64_t)));
  capture.open(path,stamps,LIE_HMS_WORDS,device.s);
 }
};
static std::unique_ptr<StageOwner> stage_owner;
static void stage_open(const char* path){
 require(!stage_owner,"Stage owner already active");
 stage_owner=std::make_unique<StageOwner>(path);
}
static uint64_t* stage_pointer(){
 require(bool(stage_owner),"Stage owner missing");
 return stage_owner->stamps+16;
}
static void stage_reset(hipStream_t stream){
 stage_stream=stream;
 stage_owner->capture.stream=stream;
 stage_owner->capture.reset();
}
static bool stage_enqueue(const lie_hmn_binding* b,bool v,void* stream){
 return lie_qualify_hc_moe_stages(b,v,stream,stage_pointer(),LIE_HMS_WORDS);
}
static void stage_retain(unsigned kind,unsigned index,unsigned rows){
 hip(hipStreamSynchronize(stage_stream));
 stage_owner->capture.retain(kind,index,rows);
}
static void stage_finish(){
 auto& owned=stage_owner->device;
 auto& capture=stage_owner->capture;
 stage_stream=owned.s;
 auto* samples=static_cast<uint64_t*>(owned.take(128*sizeof(uint64_t)));
 hip(hipMemsetAsync(samples,0xff,128*sizeof(uint64_t),owned.s));
 for(unsigned bad=0;bad<6;++bad){
  auto* p=bad==0?nullptr:bad==1?reinterpret_cast<uint64_t*>(
    reinterpret_cast<unsigned char*>(samples)+1):samples+16;
  const unsigned iterations=bad==3?0u:bad==4?65535u:bad==5?1048577u:65536u;
  require(!lie_qualify_hc_moe_clock(p,bad==2?95:96,iterations,owned.s),
          "Invalid clock binding admitted");
 }
 for(auto value:get(samples,128))require(value==UINT64_MAX,"Refused clock wrote output");
 for(unsigned round=0;round<8;++round)for(unsigned position=0;position<2;++position){
  const unsigned iterations=(round+position)%2?1048576u:65536u;
  hip(hipMemsetAsync(samples,0xff,128*sizeof(uint64_t),owned.s));
  const auto start=std::chrono::steady_clock::now();
  hip(hipEventRecord(owned.begin,owned.s));
  require(lie_qualify_hc_moe_clock(samples+16,96,iterations,owned.s),"Clock binding refused");
  hip(hipEventRecord(owned.end,owned.s));hip(hipEventSynchronize(owned.end));
  const auto stop=std::chrono::steady_clock::now();
  float elapsed=0;hip(hipEventElapsedTime(&elapsed,owned.begin,owned.end));
  const auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(stop-start).count();
  capture.retain_clock(round,position,iterations,elapsed,static_cast<uint64_t>(ns),get(samples,128));
 }
 require(std::fputs("{\"clock_complete\":true,\"cases\":16,\"refusals\":6}\n",capture.clock)>=0&&
         std::fflush(capture.clock)==0,"Clock completion write failed");
 require(capture.close(),"Stage archive close failed");
 stage_owner.reset();stage_stream=nullptr;
}
static void stage_abort(){stage_owner.reset();stage_stream=nullptr;}
