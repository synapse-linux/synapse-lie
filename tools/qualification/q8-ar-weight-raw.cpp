// SPDX-License-Identifier: MIT
// Integer transport only; all half encodings are bits, not numerical FP claims.
#include "q8-ar-weight-raw-probe.h"
#include "q8-qualification-common.hpp"
#include <fcntl.h>
#include <unistd.h>
#include <zlib.h>
static constexpr size_t Guard=16,Count=LIE_Q8_AR_RAW_PACKETS;
static_assert(sizeof(lie_q8_ar_raw_packet)==16);
static void bytes(gzFile f,const void *p,size_t n) {
  require(n<=UINT_MAX&&gzwrite(f,p,unsigned(n))==int(n),"Raw archive write failed");
}
int main(int argc,char **argv) {
  if(argc==2&&!std::strcmp(argv[1],"--build-info")) {
    std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"q8-ar-weight-raw\",\"integer_transport_only\":true,\"cases\":8,\"packets_per_case\":328000}");
    return 0;
  }
  if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
  int fd=open(argv[2],O_CREAT|O_EXCL|O_WRONLY,0600);if(fd<0)return 2;
  gzFile archive=gzdopen(fd,"wb1");if(!archive){close(fd);return 2;}
  Owned own;unsigned cases=0;bool complete=false;
  try {
    hipDeviceProp_t prop{};check(hipGetDeviceProperties(&prop,0));
    require(!std::strncmp(prop.gcnArchName,"gfx1151",7)&&(prop.gcnArchName[7]=='\0'||prop.gcnArchName[7]==':')&&prop.warpSize==32,"Unexpected device");
    check(hipStreamCreateWithFlags(&own.stream,hipStreamNonBlocking));
    auto *weights=own.take<unsigned char>(size_t(16384)*80*34+128);
    auto *input=own.take<unsigned char>(80*36);
    auto *output=own.take<lie_q8_ar_raw_packet>(Count+2*Guard);
    std::vector<unsigned char>zero(80*36,0);put(input,zero);
    std::vector<lie_q8_ar_raw_packet>blank(Count+2*Guard,{0xcdcdcdcdu,0xcdcdcdcdu,0xcdcdcdcdu,0xcdcdcdcdu});
    bytes(archive,"LIEQ8A01",8);
    for(unsigned m:{16384u,13312u})for(unsigned shift:{0u,2u,6u,14u}) {
      const size_t span=size_t(m)*80*34,base=32+shift;
      std::vector<unsigned char>source(span+128,0xa5);
      for(size_t block=0;block<size_t(m)*80;++block) {
        auto *p=source.data()+base+block*34;
        p[0]=static_cast<unsigned char>(block);p[1]=static_cast<unsigned char>(block>>8);
        // Every fetched word encodes the full block index. Scale encodings
        // repeat after 65536 blocks; code words must still catch a high-bit
        // address alias rather than repeating at the same boundary.
        for(unsigned word=0;word<8;++word) {
          const uint32_t salt=0x9e3779b9u*(word+1u);
          const uint32_t value=(word&1u?~uint32_t(block):uint32_t(block))^salt;
          std::memcpy(p+2+word*4,&value,4);
        }
      }
      put(weights,source);put(output,blank);
      lie_qwen_dense_request request{LIE_GGUF_Q8_0,2560,m,1,false,0};
      lie_q8_compact_scales_binding binding{weights+base,input,reinterpret_cast<float *>(output+Guard),span,80*36,Count*sizeof(*output)};
      require(lie_qualify_q8_ar_weight_raw(&binding,&request,Count,own.stream)==0,"Raw entry refused");
      check(hipStreamSynchronize(own.stream));
      auto result=get(output,blank.size());
      require(!std::memcmp(result.data(),blank.data(),Guard*sizeof(*output))&&
          !std::memcmp(result.data()+Guard+Count,blank.data()+Guard+Count,Guard*sizeof(*output)),"Raw output guard changed");
      for(size_t i=0;i<Count;++i) {
        const uint64_t row_slot=i/(64*5),thread=(i/5)%64,j=i%5;
        const uint64_t row=row_slot<1024?row_slot:m-1;
        const uint64_t block=(thread%32)/4+(thread/32+j*2)*8;
        const uint64_t offset=(row*80+block)*34,code=base+offset+2+4*(2*(thread%4));
        uint16_t scale;uint32_t low,high;
        std::memcpy(&scale,source.data()+base+offset,2);
        std::memcpy(&low,source.data()+code,4);std::memcpy(&high,source.data()+code+4,4);
        const auto &v=result[Guard+i];
        require(v.offset==offset&&v.scale_bits==scale&&v.codes0==low&&v.codes1==high,"Raw integer transport differs");
      }
      require(unchanged(weights,source)&&unchanged(input,zero),"Raw immutable operand changed");
      const uint64_t header[8]={cases,m,base,source.size(),Count,result.size(),Guard,0};
      bytes(archive,header,sizeof(header));bytes(archive,source.data(),source.size());bytes(archive,result.data(),result.size()*sizeof(*output));
      std::printf("{\"raw_case\":%u,\"m\":%u,\"base_offset\":%zu,\"packets\":%zu,\"integer_transport_only\":true}\n",cases++,m,base,Count);
    }
    complete=cases==8;
  }catch(const std::exception &error){std::fprintf(stderr,"Q8 raw transport: %s\n",error.what());}
  const bool retired=own.close(),closed=gzclose(archive)==Z_OK;
  std::printf("{\"raw_complete\":%s,\"cases\":%u,\"closed\":%s,\"archive_closed\":%s,\"model_inference\":false}\n",complete?"true":"false",cases,retired?"true":"false",closed?"true":"false");
  return complete&&retired&&closed?0:1;
}
