// SPDX-License-Identifier: MIT
// Full integer transport of original Q8 bytes; no floating-point conversion.
#include <hip/hip_runtime.h>
#include <zlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
#include "ssm-q8-address.h"

template<bool Buffered> __global__ void LieSsmQ8AddressCompileProbe(const uint8_t *,uint8_t *);
extern template __global__ void LieSsmQ8AddressCompileProbe<false>(const uint8_t *,uint8_t *);
extern template __global__ void LieSsmQ8AddressCompileProbe<true>(const uint8_t *,uint8_t *);

static void check(hipError_t e) { if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e)); }
static void require(bool value,const char *message) { if(!value)throw std::runtime_error(message); }

int main(int argc,char **argv) {
  if(argc==2&&!std::strcmp(argv[1],"--build-info")) {
    std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"ssm-q8-byte-transport\",\"source_bytes\":44564480,\"alignment_phases\":8,\"arms\":2,\"performance_assessed\":false}");return 0;
  }
  if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
  const int fd=open(argv[2],O_CREAT|O_EXCL|O_WRONLY,0600);if(fd<0)return 2;
  gzFile archive=gzdopen(fd,"wb1");if(!archive){close(fd);return 2;}
  hipStream_t stream=nullptr;uint8_t *source=nullptr,*output=nullptr;
  bool passed=false,closed=true;unsigned cases=0;
  try {
    hipDeviceProp_t properties{};check(hipGetDeviceProperties(&properties,0));
    require(!std::strncmp(properties.gcnArchName,"gfx1151",7)&&properties.warpSize==32,"Unexpected target");
    constexpr uint32_t W=LIE_SSM_Q8_BYTES,G=64;
    std::vector<uint8_t> payload(W),expected(W+2*G+16),observed(W+2*G);
    for(uint32_t block=0;block<W/34;++block) {
      const uint16_t scale=static_cast<uint16_t>(block);
      std::memcpy(payload.data()+block*34,&scale,2);
      for(uint32_t code=0;code<32;++code)
        payload[block*34+2+code]=static_cast<uint8_t>((block*37+code*19)^(block>>8));
    }
    check(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
    check(hipMalloc(&source,expected.size()));check(hipMalloc(&output,observed.size()));
    for(unsigned phase=0;phase<16;phase+=2) {
      std::fill(expected.begin(),expected.end(),uint8_t(0x5a));
      std::memcpy(expected.data()+G+phase,payload.data(),W);
      check(hipMemcpyAsync(source,expected.data(),expected.size(),hipMemcpyHostToDevice,stream));
      for(unsigned arm=0;arm<2;++arm) {
        check(hipMemsetAsync(output,0xa5,observed.size(),stream));
        const dim3 grid((W/34+255)/256),block(256);
        if(arm)hipLaunchKernelGGL((LieSsmQ8AddressCompileProbe<true>),grid,block,0,stream,source+G+phase,output+G);
        else hipLaunchKernelGGL((LieSsmQ8AddressCompileProbe<false>),grid,block,0,stream,source+G+phase,output+G);
        check(hipGetLastError());
        check(hipMemcpyAsync(observed.data(),output,observed.size(),hipMemcpyDeviceToHost,stream));
        check(hipStreamSynchronize(stream));
        require(!std::memcmp(observed.data()+G,payload.data(),W),"Original Q8 bytes changed");
        for(unsigned i=0;i<G;++i)
          require(observed[i]==0xa5&&observed[G+W+i]==0xa5,"Transport guard changed");
        const uint32_t header[8]={UINT32_C(0x51524238),1,phase,arm,W,G,W+2*G,0};
        require(gzwrite(archive,header,sizeof(header))==int(sizeof(header))&&
            gzwrite(archive,observed.data(),observed.size())==int(observed.size()),"Transport archive write failed");
        std::printf("{\"q8_transport\":true,\"phase\":%u,\"arm\":%u,\"bytes\":%u,\"mismatches\":0,\"guards\":true}\n",phase,arm,W);
        ++cases;
      }
      std::vector<uint8_t> unchanged(expected.size());
      check(hipMemcpyAsync(unchanged.data(),source,unchanged.size(),hipMemcpyDeviceToHost,stream));
      check(hipStreamSynchronize(stream));require(unchanged==expected,"Source bytes changed");
    }
    passed=cases==16;
  }catch(const std::exception &e){std::fprintf(stderr,"SSM Q8 byte transport: %s\n",e.what());}
  if(stream&&hipStreamSynchronize(stream)!=hipSuccess)closed=false;
  if(output&&hipFree(output)!=hipSuccess)closed=false;
  if(source&&hipFree(source)!=hipSuccess)closed=false;
  if(stream&&hipStreamDestroy(stream)!=hipSuccess)closed=false;
  const bool archive_closed=gzclose(archive)==Z_OK;
  std::printf("{\"complete\":%s,\"cases\":%u,\"closed\":%s,\"archive_closed\":%s,\"performance_assessed\":false}\n",passed?"true":"false",cases,closed?"true":"false",archive_closed?"true":"false");
  return passed&&closed&&archive_closed?0:1;
}
