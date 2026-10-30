// SPDX-License-Identifier: MIT
// Host file/span lifetime and timestamp-policy tests, never GPU evidence.
#include "hc-moe-stage-probe.h"
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>
using hipStream_t=void*;
static constexpr int hipDeviceAttributeWallClockRate=0;
static int hipDeviceGetAttribute(int* r,int,int){*r=1000;return 0;}
static int hipMemsetAsync(void* p,int c,size_t n,hipStream_t){std::memset(p,c,n);return 0;}
static int hipStreamSynchronize(hipStream_t){return 0;}
static void require(bool b,const char* s){if(!b)throw std::runtime_error(s);}
static void check(int c){require(c==0,"Fake HIP failure");}
template<class T>static std::vector<T> get(const T* p,size_t n){return {p,p+n};}
#include "hc-moe-stage-capture.hpp"
template<class F>static void reject(F f){bool failed=false;try{f();}catch(const std::runtime_error&){failed=true;}require(failed,"Bad capture accepted");}
int main(){
 char temp[]="/tmp/lie-hc-stage-cpu-XXXXXX";
 require(mkdtemp(temp)!=nullptr,"Temporary directory failed");
 const std::filesystem::path root=temp;
 try{
  std::vector<uint64_t> data(LIE_HMS_WORDS+32);
  HcMoeStageCapture capture;
  reject([&]{capture.reset();});
  capture.open((root/"complete").c_str(),data.data(),LIE_HMS_WORDS,nullptr);
  reject([&]{capture.open((root/"another").c_str(),data.data(),LIE_HMS_WORDS,nullptr);});
  auto fill=[&]{capture.reset();for(size_t i=16;i<16+16*48;i+=6){
    // Equal short intervals are unresolved, not an empty total span.
    data[i]=100;data[i+1]=100;data[i+2]=101;data[i+3]=101;data[i+4]=102;data[i+5]=102;
   }};
  fill();capture.retain(0,0,16);
  data[16+2]=99;reject([&]{capture.retain(0,1,16);});
  fill();data[0]=0;reject([&]{capture.retain(0,2,16);});
  fill();data[16+16*48]=0;reject([&]{capture.retain(0,3,16);});
  fill();data[16+5]=UINT64_MAX;reject([&]{capture.retain(0,4,16);});
  fill();for(unsigned j=0;j<6;++j)data[16+j]=100;
  reject([&]{capture.retain(0,5,16);});
  fill();reject([&]{capture.retain(0,6,0);});
  fill();reject([&]{capture.retain(0,7,2050);});
  require(capture.close()&&capture.close(),"Close not idempotent");
  require(!capture.raw&&!capture.meta&&!capture.clock&&!capture.buffer,"Capture owner not retired");
  reject([&]{capture.retain(0,8,16);});
  const auto path=(root/"destructor").string();
  {HcMoeStageCapture local;local.open(path.c_str(),data.data(),LIE_HMS_WORDS,nullptr);}
  // Destructor closes files; exclusive creation still refuses retained evidence.
  HcMoeStageCapture existing;
  reject([&]{existing.open(path.c_str(),data.data(),LIE_HMS_WORDS,nullptr);});
  require(existing.close(),"Existing-file cleanup failed");
  std::filesystem::remove_all(root);
 }catch(...){std::filesystem::remove_all(root);throw;}
}
