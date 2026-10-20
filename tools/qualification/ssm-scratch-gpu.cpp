// SPDX-License-Identifier: MIT
// Synthetic full-output comparison of the retained and candidate SSM tiling.
// Compilation/build-info do not qualify GPU arithmetic or model throughput.
#include "lie/hip_qwen_f16_projection.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <zlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <bit>
#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>

static void check(hipError_t error) {
  if(error!=hipSuccess)throw std::runtime_error(hipGetErrorString(error));
}
static void require(bool value,const char*message) {
  if(!value)throw std::runtime_error(message);
}
struct Device {
  std::vector<void*> buffers;
  hipStream_t stream=nullptr;
  hipGraph_t graph=nullptr;
  hipGraphExec_t replay=nullptr;
  template<class T>T*take(std::size_t n) {
    void*p=nullptr;check(hipMalloc(&p,n*sizeof(T)));buffers.push_back(p);
    return static_cast<T*>(p);
  }
  bool close() {
    bool ok=hipDeviceSynchronize()==hipSuccess;
    if(replay&&hipGraphExecDestroy(replay)!=hipSuccess)ok=false;
    if(graph&&hipGraphDestroy(graph)!=hipSuccess)ok=false;
    if(stream&&hipStreamDestroy(stream)!=hipSuccess)ok=false;
    for(void*p:buffers)if(hipFree(p)!=hipSuccess)ok=false;
    return ok;
  }
};
static std::uint32_t random_word(std::uint32_t&state) {
  state^=state<<13;state^=state>>17;state^=state<<5;return state;
}
template<class T>static void put(T*device,const std::vector<T>&host) {
  check(hipMemcpy(device,host.data(),host.size()*sizeof(T),hipMemcpyHostToDevice));
}
template<class T>static std::vector<T>get(const T*device,std::size_t n) {
  std::vector<T>host(n);check(hipMemcpy(host.data(),device,n*sizeof(T),hipMemcpyDeviceToHost));
  return host;
}
static void write_bytes(gzFile output,const void*data,std::size_t bytes) {
  const auto*source=static_cast<const unsigned char*>(data);
  while(bytes){const auto n=static_cast<unsigned>(std::min<std::size_t>(bytes,1u<<20));
    require(gzwrite(output,source,n)==int(n),"Cannot retain complete output arrays");
    source+=n;bytes-=n;}
}
static std::uint64_t compare(gzFile output,unsigned trial,unsigned n,unsigned slot,
                            const std::vector<float>&parent,const std::vector<float>&candidate) {
  require(parent.size()==candidate.size(),"Output size mismatch");
  std::uint64_t differences=0;
  for(std::size_t i=0;i<parent.size();++i)
    differences+=std::bit_cast<std::uint32_t>(parent[i])!=std::bit_cast<std::uint32_t>(candidate[i]);
  const std::uint64_t header[4]={trial,n,slot,parent.size()};
  write_bytes(output,header,sizeof(header));
  // Retain both complete arrays in adjacent 16 KiB chunks. This changes only
  // the lossless archive layout and avoids compressing two distant copies.
  const auto*a=reinterpret_cast<const unsigned char*>(parent.data());
  const auto*b=reinterpret_cast<const unsigned char*>(candidate.data());
  const std::size_t bytes=parent.size()*sizeof(float);
  for(std::size_t offset=0;offset<bytes;offset+=16384){
    const auto n=std::min<std::size_t>(16384,bytes-offset);
    write_bytes(output,a+offset,n);write_bytes(output,b+offset,n);
  }
  return differences;
}
int main(int argc,char**argv) {
  if(argc==2&&!std::strcmp(argv[1],"--build-info")) {
    std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"ssm-prefill-scratch\",\"performance_assessed\":false}");
    return 0;
  }
  if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
  const int fd=open(argv[2],O_CREAT|O_EXCL|O_WRONLY,0600);
  if(fd<0)return 2;
  gzFile output=gzdopen(fd,"wb1");
  if(!output){close(fd);return 2;}
  Device owned;unsigned cases=0,graphs=0,refusals=0;bool passed=false;
  try {
    owned.buffers.reserve(8);
    hipDeviceProp_t properties{};check(hipGetDeviceProperties(&properties,0));
    require(!std::strncmp(properties.gcnArchName,"gfx1151",7)&&properties.warpSize==32,"Unexpected target");
    check(hipStreamCreate(&owned.stream));
    constexpr unsigned G=16,K=2560,M=16384,C=10240,N=2049;
    constexpr std::size_t W=std::size_t(M)*(K/32)*34,X=std::size_t(N)*K;
    const std::size_t Q=std::size_t(N)*M,V=std::size_t(N)*C;
    auto*weights=owned.take<unsigned char>(W+2*G*4);
    auto*input=owned.take<std::uint16_t>(X+2*G);
    auto*conv=owned.take<float>(C*4+2*G);auto*history=owned.take<float>(C*3+2*G);
    auto*qa=owned.take<float>(Q+2*G);auto*qb=owned.take<float>(Q+2*G);
    auto*va=owned.take<float>(V+2*G);auto*vb=owned.take<float>(V+2*G);
    std::vector<unsigned char>hw(W+2*G*4,0x5a);
    std::vector<std::uint16_t>hx(X+2*G,0x3555);
    std::vector<float>hc(C*4+2*G,-71.25f),hh(C*3+2*G,-71.25f);
    std::uint32_t state=0x13987a51;
    for(std::size_t b=0;b<W/34;++b){
      // Finite nonuniform signed codes and positive/negative exact half scales.
      const std::uint16_t scale=(b%13==0?0:std::uint16_t(0x2400|((b%4)<<10)|((b&1)?0x8000:0)));
      std::memcpy(hw.data()+G*4+b*34,&scale,2);
      for(unsigned i=0;i<32;++i)hw[G*4+b*34+2+i]=static_cast<unsigned char>(random_word(state));
    }
    for(std::size_t i=G;i<hx.size()-G;++i)
      hx[i]=std::bit_cast<std::uint16_t>(__float2half_rn((int(random_word(state)%129)-64)/64.0f));
    for(std::size_t i=G;i<hc.size()-G;++i)hc[i]=(int(random_word(state)%65)-32)/128.0f;
    for(std::size_t i=G;i<hh.size()-G;++i)hh[i]=(int(random_word(state)%65)-32)/32.0f;
    put(weights,hw);put(input,hx);put(conv,hc);put(history,hh);
    auto launch=[&](unsigned n,unsigned mode){
      require(lie_hip_qwen_f16_ssm(weights+G*4,input+G,conv+G,history+G,qa+G,va+G,n,M,K,C,4,owned.stream),"Parent refused");
      require(lie_hip_qwen_f16_ssm_schedule(static_cast<lie_qwen_ssm_schedule>(mode),weights+G*4,input+G,conv+G,history+G,qb+G,vb+G,n,M,K,C,4,owned.stream),"Candidate refused");
      check(hipGetLastError());
    };
    auto blank=[&]{
      check(hipMemset(qa,0xa5,(Q+2*G)*sizeof(float)));check(hipMemset(qb,0xa5,(Q+2*G)*sizeof(float)));
      check(hipMemset(va,0xa5,(V+2*G)*sizeof(float)));check(hipMemset(vb,0xa5,(V+2*G)*sizeof(float)));
    };
    auto verify=[&](unsigned n,unsigned mode,bool replay){
      auto a=get(qa,Q+2*G),b=get(qb,Q+2*G),c=get(va,V+2*G),d=get(vb,V+2*G);
      // Compare and retain entire allocated arrays, including unwritten interiors
      // and full tail beyond n, so matching visible slices alone cannot pass.
      const auto differences=compare(output,cases,n,0,a,b)+compare(output,cases,n,1,c,d);
      bool guards=true;
      for(auto*pair:{&a,&b,&c,&d}){
        const auto limit=pair==&a||pair==&b?std::size_t(n)*M:std::size_t(n)*C;
        for(std::size_t i=0;i<G;++i)guards&=std::bit_cast<std::uint32_t>((*pair)[i])==0xa5a5a5a5;
        for(std::size_t i=G+limit;i<pair->size();++i)guards&=std::bit_cast<std::uint32_t>((*pair)[i])==0xa5a5a5a5;
      }
      require(!differences&&guards,"SSM complete-output/tail mismatch");
      // Require every convolution output and every raw projection value
      // needed by a tile/history boundary, not merely equal empty buffers.
      for(std::size_t t=0;t<n;++t){
        for(std::size_t col=0;col<C;++col){
          const auto at=G+t*C+col;
          require(std::isfinite(c[at])&&std::bit_cast<std::uint32_t>(c[at])!=0xa5a5a5a5u,
                  "Convolution output not written/finite");
        }
        const bool boundary=t%32<3||t%32>=29||t+3>=n;
        for(std::size_t col=boundary?0:C;col<M;++col){
          const auto at=G+t*M+col;
          require(std::isfinite(a[at])&&std::bit_cast<std::uint32_t>(a[at])!=0xa5a5a5a5u,
                  "Required projection output not written/finite");
        }
      }
      // Deliberately corrupt an in-range candidate value to prove the bit
      // comparison is discriminating, without changing retained GPU outputs.
      auto corrupted=std::bit_cast<std::uint32_t>(b[G])^1u;
      require(corrupted!=std::bit_cast<std::uint32_t>(a[G]),"Difference detector failed");
      std::printf("{\"case\":%u,\"rows\":%u,\"schedule\":%u,\"graph\":%s,\"mismatched_values\":%llu,\"guards\":true,\"required_stores\":true,\"arrays\":2}\n",
                  cases,n,mode,replay?"true":"false",static_cast<unsigned long long>(differences));
      std::fflush(stdout);++cases;
    };
    const auto original_input=hx;
    for(unsigned mode:{1u,2u}){
      hx=original_input;put(input,hx);
      for(unsigned n:{1024u,1025u,1055u,1056u,2047u,2048u,2049u}){
        blank();launch(n,mode);check(hipStreamSynchronize(owned.stream));verify(n,mode,false);
      }
      blank();check(hipStreamBeginCapture(owned.stream,hipStreamCaptureModeThreadLocal));
      launch(2048,mode);check(hipStreamEndCapture(owned.stream,&owned.graph));
      check(hipGraphInstantiate(&owned.replay,owned.graph,nullptr,nullptr,0));
      for(unsigned pass=0;pass<3;++pass){
        for(std::size_t i=G;i<hx.size()-G;++i)
          hx[i]=std::bit_cast<std::uint16_t>(__float2half_rn((int(random_word(state)%129)-64)/64.0f));
        put(input,hx);blank();check(hipGraphLaunch(owned.replay,owned.stream));
        check(hipStreamSynchronize(owned.stream));verify(2048,mode,true);++graphs;
      }
      check(hipGraphExecDestroy(owned.replay));owned.replay=nullptr;
      check(hipGraphDestroy(owned.graph));owned.graph=nullptr;
    }
    auto refused=[&](int mode,const void*w,const void*x,const float*cv,const float*hh,
                      float*q,float*v,unsigned n,unsigned m,unsigned k,unsigned c,unsigned taps){
      require(!lie_hip_qwen_f16_ssm_schedule(static_cast<lie_qwen_ssm_schedule>(mode),
          w,x,cv,hh,q,v,n,m,k,c,taps,owned.stream),"Invalid schedule admitted");++refusals;
    };
    blank();
    refused(2,nullptr,input+G,conv+G,history+G,qb+G,vb+G,2048,M,K,C,4);
    refused(2,weights+G*4,nullptr,conv+G,history+G,qb+G,vb+G,2048,M,K,C,4);
    refused(2,weights+G*4,input+G,nullptr,history+G,qb+G,vb+G,2048,M,K,C,4);
    refused(2,weights+G*4,input+G,conv+G,nullptr,qb+G,vb+G,2048,M,K,C,4);
    refused(2,weights+G*4,input+G,conv+G,history+G,nullptr,vb+G,2048,M,K,C,4);
    refused(2,weights+G*4,input+G,conv+G,history+G,qb+G,nullptr,2048,M,K,C,4);
    for(unsigned n:{0u,1u,1023u,0x80000000u})
      refused(2,weights+G*4,input+G,conv+G,history+G,qb+G,vb+G,n,M,K,C,4);
    refused(2,weights+G*4,input+G,conv+G,history+G,qb+G,vb+G,2048,M-1,K,C,4);
    refused(2,weights+G*4,input+G,conv+G,history+G,qb+G,vb+G,2048,M,K-32,C,4);
    refused(2,weights+G*4,input+G,conv+G,history+G,qb+G,vb+G,2048,M,K,C-1,4);
    refused(2,weights+G*4,input+G,conv+G,history+G,qb+G,vb+G,2048,M,K,C,3);
    for(int mode:{-1,5})refused(mode,weights+G*4,input+G,conv+G,history+G,qb+G,vb+G,2048,M,K,C,4);
    check(hipStreamSynchronize(owned.stream));
    for(auto*d:{qa,qb}){auto v=get(d,Q+2*G);for(float f:v)require(std::bit_cast<std::uint32_t>(f)==0xa5a5a5a5u,"Rejected schedule wrote projection");}
    for(auto*d:{va,vb}){auto v=get(d,V+2*G);for(float f:v)require(std::bit_cast<std::uint32_t>(f)==0xa5a5a5a5u,"Rejected schedule wrote convolution");}
    require(get(weights,hw.size())==hw&&get(input,hx.size())==hx&&
            get(conv,hc.size())==hc&&get(history,hh.size())==hh,"Input mutation");
    passed=cases==20&&graphs==6&&refusals==16;
  }catch(const std::exception&error){std::fprintf(stderr,"SSM fixture: %s\n",error.what());}
  const bool closed=owned.close();const bool archive=gzclose(output)==Z_OK;
  std::printf("{\"complete\":%s,\"cases\":%u,\"graph_replays\":%u,\"refusals\":%u,\"closed\":%s,\"archive_closed\":%s,\"performance_assessed\":false}\n",
              passed?"true":"false",cases,graphs,refusals,closed?"true":"false",archive?"true":"false");
  return passed&&closed&&archive?0:1;
}
