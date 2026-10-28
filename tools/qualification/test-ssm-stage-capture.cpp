// SPDX-License-Identifier: MIT
// CPU-only ownership fixture. HIP stubs test file/span handling, not a device.
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>
#include <unistd.h>
using hipStream_t=void *;
static constexpr int hipDeviceAttributeWallClockRate=0;
static int fake_rate=1000;
static int hipDeviceGetAttribute(int *rate,int,int){*rate=fake_rate;return 0;}
static int hipMemsetAsync(void*p,int value,std::size_t n,hipStream_t){std::memset(p,value,n);return 0;}
static void require(bool b,const char *s){if(!b)throw std::runtime_error(s);}
static void check(int code){require(code==0,"Fake HIP failure");}
template<class T>static std::vector<T> get(const T*p,std::size_t n){return {p,p+n};}
static bool lie_qualify_ssm_stages(const void*,const void*,const float*,const float*,
    float*,float*,unsigned,unsigned,unsigned,unsigned,unsigned,void*,uint64_t*,std::size_t){return false;}
#include "ssm-stage-capture.hpp"

int main(){
  char temp[]="/tmp/lie-ssm-stage-cpu-XXXXXX";
  require(mkdtemp(temp)!=nullptr,"Temporary directory failed");
  const std::filesystem::path root=temp;
  constexpr std::size_t words=17*64*8*3;
  std::vector<uint64_t> data(words+32);
  try {
    SsmStageCapture capture;
    const auto path=(root/"complete").string();
    capture.open(path.c_str(),data.data(),words,nullptr);
    capture.reset();capture.require_blank();
    constexpr std::size_t active=8*64*8*3;
    for(std::size_t i=16;i<16+active;i+=3){data[i]=i;data[i+1]=i+1;data[i+2]=i+2;}
    capture.retain(0,0,1024);
    data[17]=data[16];
    bool invalid_order=false;
    try{capture.retain(0,1,1024);}catch(const std::runtime_error&){invalid_order=true;}
    require(invalid_order,"Legacy strict SSM timestamp order relaxed");
    data[17]=data[16]+1;
    capture.retain_clock(0,0,65536,1.25,2000000,std::vector<uint64_t>(128,1));
    require(capture.close()&&capture.close(),"Close not idempotent");
    require(!capture.raw&&!capture.meta&&!capture.clock,"File ownership retained after close");
    // Retention precedes validation: the deliberately rejected ordering is
    // preserved as a complete second span, including its guards and tail.
    require(std::filesystem::file_size(path+".stages.bin")==2*(32+data.size()*8),"Incomplete span archive");
    require(std::filesystem::file_size(path+".clock.jsonl")>256,"Incomplete clock archive");
    SsmStageCapture existing;
    bool rejected=false;
    try{existing.open(path.c_str(),data.data(),words,nullptr);}catch(const std::runtime_error&){rejected=true;}
    require(rejected&&existing.close(),"Existing raw file was overwritten");
    const auto partial=(root/"partial").string();
    FILE *sentinel=std::fopen((partial+".stages.jsonl").c_str(),"wx");
    require(sentinel&&std::fputs("keep",sentinel)>=0&&std::fclose(sentinel)==0,"Sentinel failed");
    SsmStageCapture failed_meta;rejected=false;
    try{failed_meta.open(partial.c_str(),data.data(),words,nullptr);}catch(const std::runtime_error&){rejected=true;}
    require(rejected&&failed_meta.close()&&!failed_meta.raw&&!failed_meta.meta,"Partial files not closed");
    require(std::filesystem::file_size(partial+".stages.jsonl")==4,"Existing metadata changed");
    const auto clock_path=(root/"partial-clock").string();
    sentinel=std::fopen((clock_path+".clock.jsonl").c_str(),"wx");
    require(sentinel&&std::fputs("keep",sentinel)>=0&&std::fclose(sentinel)==0,"Clock sentinel failed");
    SsmStageCapture failed_clock;rejected=false;
    try{failed_clock.open(clock_path.c_str(),data.data(),words,nullptr);}catch(const std::runtime_error&){rejected=true;}
    require(rejected&&failed_clock.close()&&!failed_clock.raw&&!failed_clock.meta&&!failed_clock.clock,
            "Partial clock failure not closed");
    require(std::filesystem::file_size(clock_path+".clock.jsonl")==4,"Clock sentinel overwritten");
    SsmStageCapture failed_rate;rejected=false;fake_rate=0;
    try{failed_rate.open((root/"bad-rate").c_str(),data.data(),words,nullptr);}catch(const std::runtime_error&){rejected=true;}
    require(rejected&&failed_rate.close(),"Bad-rate cleanup failed");
    std::filesystem::remove_all(root);
  }catch(...){std::filesystem::remove_all(root);throw;}
}
