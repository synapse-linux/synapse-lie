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
struct PendingSet {void *data;int value;std::size_t bytes;hipStream_t stream;};
static std::vector<PendingSet> pending;
static unsigned reads=0,synchronizations=0;
static int completion_error=0;
static hipStream_t completed_stream=nullptr;
static int hipMemsetAsync(void*p,int value,std::size_t n,hipStream_t s){
  pending.push_back({p,value,n,s});return 0;
}
static int hipStreamSynchronize(hipStream_t s){
  ++synchronizations;completed_stream=s;
  if(completion_error)return completion_error;
  for(auto it=pending.begin();it!=pending.end();){
    if(it->stream==s){std::memset(it->data,it->value,it->bytes);it=pending.erase(it);}
    else ++it;
  }
  return 0;
}
static void require(bool b,const char *s){if(!b)throw std::runtime_error(s);}
static void check(int code){require(code==0,"Fake HIP failure");}
template<class T>static std::vector<T> get(const T*p,std::size_t n){++reads;return {p,p+n};}
static bool lie_qualify_ssm_stages(const void*,const void*,const float*,const float*,
    float*,float*,unsigned,unsigned,unsigned,unsigned,unsigned,void*,uint64_t*,std::size_t){return false;}
#if defined(LIE_TEST_SSM_BUFFER_STAGES)
#define LIE_SSM_CURRENT_STAGE_MARKS 8u
#define LIE_SSM_CURRENT_STAGE_WORDS (17u*64u*8u*8u)
#define lie_qualify_ssm_current_stages lie_qualify_ssm_stages
#include "ssm-current-stages-capture.hpp"
using Capture=SsmCurrentStageCapture;
constexpr size_t marks=8;
#else
#include "ssm-stage-capture.hpp"
using Capture=SsmStageCapture;
constexpr size_t marks=3;
#endif

int main(){
  char temp[]="/tmp/lie-ssm-stage-cpu-XXXXXX";
  require(mkdtemp(temp)!=nullptr,"Temporary directory failed");
  const std::filesystem::path root=temp;
  constexpr std::size_t words=17*64*8*marks;
  std::vector<uint64_t> data(words+32);
  try {
    Capture capture;
    const auto path=(root/"complete").string();
    const auto owned_stream=reinterpret_cast<hipStream_t>(std::uintptr_t{0x33});
    capture.open(path.c_str(),data.data(),words,owned_stream);
    capture.reset();
    require(data[16]==0&&!pending.empty(),"Fixture completed asynchronous reset eagerly");
    capture.require_blank();
    require(synchronizations==1&&completed_stream==owned_stream&&pending.empty()&&reads==1,
            "Blank read did not retire its own asynchronous reset");
    // A rejected launch that really writes must still be caught, after reset
    // and every subsequent write in this stream have completed.
    capture.reset();hipMemsetAsync(data.data()+16,0,sizeof(uint64_t),owned_stream);
    bool wrote=false;try{capture.require_blank();}catch(const std::runtime_error&){wrote=true;}
    require(wrote&&data[16]==0,"Completed rejected-launch write was hidden");
    // Completion failure must abort before inspecting or clearing stale data.
    capture.reset();completion_error=17;const auto before_reads=reads;
    bool failed_completion=false;
    try{capture.require_blank();}catch(const std::runtime_error&){failed_completion=true;}
    require(failed_completion&&reads==before_reads&&!pending.empty(),
            "Completion failure was converted into a buffer result");
    completion_error=0;capture.require_blank();
    uint64_t unrelated=7;
    const auto other_stream=reinterpret_cast<hipStream_t>(std::uintptr_t{0x44});
    hipMemsetAsync(&unrelated,0,sizeof(unrelated),other_stream);
    capture.reset();capture.require_blank();
    require(unrelated==7&&pending.size()==1,"Capture waited for a foreign stream");
    check(hipStreamSynchronize(other_stream));require(unrelated==0&&pending.empty(),"Foreign fixture did not retire");
    constexpr std::size_t active=8*64*8*marks;
    for(std::size_t i=16;i<16+active;i+=marks)
      for(unsigned j=0;j<marks;++j)data[i+j]=i+j;
    capture.retain(0,0,1024);
    data[17]=data[16];
    bool invalid_order=false;
    try{capture.retain(0,1,1024);}catch(const std::runtime_error&){invalid_order=true;}
    require(invalid_order==(marks==3),"Timestamp order policy differs");
    // Both protocols refuse a decreasing interval. The four-marker protocol
    // retains equal first-fetch ticks as unresolved rather than inventing time.
    data[17]=data[16]-1;bool decreasing=false;
    try{capture.retain(0,2,1024);}catch(const std::runtime_error&){decreasing=true;}
    require(decreasing,"Decreasing timestamp order accepted");
    data[17]=data[16]+1;
    capture.retain_clock(0,0,65536,1.25,2000000,std::vector<uint64_t>(128,1));
    require(capture.close()&&capture.close(),"Close not idempotent");
    require(!capture.raw&&!capture.meta&&!capture.clock,"File ownership retained after close");
    // Retention precedes validation: the deliberately rejected ordering is
    // preserved as a complete second span, including its guards and tail.
    require(std::filesystem::file_size(path+".stages.bin")==3*(32+data.size()*8),"Incomplete span archive");
    require(std::filesystem::file_size(path+".clock.jsonl")>256,"Incomplete clock archive");
    Capture existing;
    bool rejected=false;
    try{existing.open(path.c_str(),data.data(),words,nullptr);}catch(const std::runtime_error&){rejected=true;}
    require(rejected&&existing.close(),"Existing raw file was overwritten");
    const auto partial=(root/"partial").string();
    FILE *sentinel=std::fopen((partial+".stages.jsonl").c_str(),"wx");
    require(sentinel&&std::fputs("keep",sentinel)>=0&&std::fclose(sentinel)==0,"Sentinel failed");
    Capture failed_meta;rejected=false;
    try{failed_meta.open(partial.c_str(),data.data(),words,nullptr);}catch(const std::runtime_error&){rejected=true;}
    require(rejected&&failed_meta.close()&&!failed_meta.raw&&!failed_meta.meta,"Partial files not closed");
    require(std::filesystem::file_size(partial+".stages.jsonl")==4,"Existing metadata changed");
    const auto clock_path=(root/"partial-clock").string();
    sentinel=std::fopen((clock_path+".clock.jsonl").c_str(),"wx");
    require(sentinel&&std::fputs("keep",sentinel)>=0&&std::fclose(sentinel)==0,"Clock sentinel failed");
    Capture failed_clock;rejected=false;
    try{failed_clock.open(clock_path.c_str(),data.data(),words,nullptr);}catch(const std::runtime_error&){rejected=true;}
    require(rejected&&failed_clock.close()&&!failed_clock.raw&&!failed_clock.meta&&!failed_clock.clock,
            "Partial clock failure not closed");
    require(std::filesystem::file_size(clock_path+".clock.jsonl")==4,"Clock sentinel overwritten");
    Capture failed_rate;rejected=false;fake_rate=0;
    try{failed_rate.open((root/"bad-rate").c_str(),data.data(),words,nullptr);}catch(const std::runtime_error&){rejected=true;}
    require(rejected&&failed_rate.close(),"Bad-rate cleanup failed");
    std::filesystem::remove_all(root);
  }catch(...){std::filesystem::remove_all(root);throw;}
}
