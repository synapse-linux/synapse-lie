// SPDX-License-Identifier: MIT
// Every original scale/code tuple, all half bit patterns, guarded alignment phases.
#include <hip/hip_runtime.h>
#include <zlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
#include "lie/qwen_iq2_weight_address.h"
template<int Mode>__global__ void LieIq2WeightRawTransport(const uint8_t *,uint8_t *,uint32_t);
extern template __global__ void LieIq2WeightRawTransport<0>(const uint8_t *,uint8_t *,uint32_t);
extern template __global__ void LieIq2WeightRawTransport<1>(const uint8_t *,uint8_t *,uint32_t);
extern template __global__ void LieIq2WeightRawTransport<2>(const uint8_t *,uint8_t *,uint32_t);
static void check(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
static void require(bool v,const char *m){if(!v)throw std::runtime_error(m);}
static_assert(std::endian::native==std::endian::little,"Raw archive is little-endian");
int main(int argc,char **argv) {
  constexpr uint32_t E=11,S=E*LIE_IQ2_WEIGHT_EXPERT_BYTES,W=E*640*80*10,G=64;
  if(argc==2&&!std::strcmp(argv[1],"--build-info")) {
    std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"iq2-weight-byte-transport\",\"experts\":11,\"source_bytes\":4646400,\"tuple_bytes\":5632000,\"alignment_phases\":8,\"arms\":3,\"performance_assessed\":false}");return 0;
  }
  if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
  int fd=open(argv[2],O_CREAT|O_EXCL|O_WRONLY,0600);if(fd<0)return 2;
  gzFile archive=gzdopen(fd,"wb1");if(!archive){close(fd);return 2;}
  hipStream_t stream=nullptr;uint8_t *source=nullptr,*output=nullptr;
  bool passed=false,closed=true;unsigned cases=0;
  try {
    hipDeviceProp_t prop{};check(hipGetDeviceProperties(&prop,0));
    require(!std::strncmp(prop.gcnArchName,"gfx1151",7)&&prop.warpSize==32,"Unexpected IQ2 transport target");
    std::vector<uint8_t> payload(S),tuples(W),input(S+2*G+16),observed(W+2*G);
    for(uint32_t block=0;block<S/66;++block) {
      const uint16_t scale=static_cast<uint16_t>(block);
      std::memcpy(payload.data()+block*66,&scale,2);
      for(uint32_t code=0;code<64;++code)payload[block*66+2+code]=uint8_t((block*37+code*19)^(block>>8));
    }
    // Independent original block/field coordinates, not device helper calls.
    for(uint32_t row=0;row<E*640;++row)for(uint32_t group=0;group<80;++group) {
      const uint32_t block=row*10+group/8,record=(row*80+group)*10;
      std::memcpy(tuples.data()+record,payload.data()+block*66,2);
      std::memcpy(tuples.data()+record+2,payload.data()+block*66+2+(group%8)*8,8);
    }
    check(hipStreamCreateWithFlags(&stream,hipStreamNonBlocking));
    check(hipMalloc(&source,input.size()));check(hipMalloc(&output,observed.size()));
    for(unsigned phase=0;phase<16;phase+=2) {
      std::fill(input.begin(),input.end(),uint8_t(0x5a));
      std::memcpy(input.data()+G+phase,payload.data(),S);
      check(hipMemcpyAsync(source,input.data(),input.size(),hipMemcpyHostToDevice,stream));
      for(unsigned arm=0;arm<3;++arm) {
        check(hipMemsetAsync(output,0xa5,observed.size(),stream));
        if(arm==0)hipLaunchKernelGGL((LieIq2WeightRawTransport<0>),dim3(5,E),dim3(256),0,stream,source+G+phase,output+G,E);
        else if(arm==1)hipLaunchKernelGGL((LieIq2WeightRawTransport<1>),dim3(5,E),dim3(256),0,stream,source+G+phase,output+G,E);
        else hipLaunchKernelGGL((LieIq2WeightRawTransport<2>),dim3(5,E),dim3(256),0,stream,source+G+phase,output+G,E);
        check(hipGetLastError());
        check(hipMemcpyAsync(observed.data(),output,observed.size(),hipMemcpyDeviceToHost,stream));check(hipStreamSynchronize(stream));
        require(!std::memcmp(observed.data()+G,tuples.data(),W),"Original IQ2 scale/code tuple changed");
        for(unsigned i=0;i<G;++i)require(observed[i]==0xa5&&observed[G+W+i]==0xa5,"IQ2 transport guard changed");
        const uint32_t header[8]={UINT32_C(0x49515241),1,phase,arm,S,W,G,E};
        require(gzwrite(archive,header,sizeof(header))==int(sizeof(header))&&gzwrite(archive,observed.data(),observed.size())==int(observed.size()),"IQ2 transport archive write failed");
        std::printf("{\"iq2_transport\":true,\"phase\":%u,\"arm\":%u,\"source_bytes\":%u,\"tuple_bytes\":%u,\"every_scale_group_observed\":true,\"mismatches\":0,\"guards\":true}\n",phase,arm,S,W);++cases;
      }
      std::vector<uint8_t> original(input.size());check(hipMemcpyAsync(original.data(),source,original.size(),hipMemcpyDeviceToHost,stream));
      check(hipStreamSynchronize(stream));require(original==input,"Original IQ2 source bytes changed");
    }
    passed=cases==24;
  }catch(const std::exception&e){std::fprintf(stderr,"IQ2 byte transport: %s\n",e.what());}
  if(stream&&hipStreamSynchronize(stream)!=hipSuccess)closed=false;
  if(output&&hipFree(output)!=hipSuccess)closed=false;
  if(source&&hipFree(source)!=hipSuccess)closed=false;
  if(stream&&hipStreamDestroy(stream)!=hipSuccess)closed=false;
  const bool archived=gzclose(archive)==Z_OK;
  std::printf("{\"complete\":%s,\"cases\":%u,\"closed\":%s,\"archive_closed\":%s,\"performance_assessed\":false}\n",passed?"true":"false",cases,closed?"true":"false",archived?"true":"false");
  return passed&&closed&&archived?0:1;
}
