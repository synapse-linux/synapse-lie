// SPDX-License-Identifier: MIT
// Complete materialized HC norm/injection chain, synthetic operands only.
#include "../../kernels/hip/qwen_flash/hc.hip"
#include "hc-next-parent.hpp"
#include <zlib.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
static void require(bool b,const char*m){if(!b)throw std::runtime_error(m);}
static void hip(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
constexpr size_t G=16,H=2560,D=H*4;
static uint32_t rng(uint32_t&x){x^=x<<13;x^=x>>17;x^=x<<5;return x;}
static float random(uint32_t&x){return float(int(rng(x)%65537)-32768)/65536.f;}
struct Device {
 std::vector<void*> buffers;hipStream_t stream{};hipEvent_t begin{},end{};
 template<class T>T*take(size_t n){void*p;hip(hipMalloc(&p,n*sizeof(T)));buffers.push_back(p);return static_cast<T*>(p);}
 void close(){hip(hipStreamSynchronize(stream));for(auto*p:buffers)hip(hipFree(p));buffers.clear();hip(hipEventDestroy(begin));hip(hipEventDestroy(end));hip(hipStreamDestroy(stream));}
 ~Device(){for(auto*p:buffers)hipFree(p);}
};
template<class T>static void put(Device&d,T*p,const std::vector<T>&v){hip(hipMemcpyAsync(p,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice,d.stream));hip(hipStreamSynchronize(d.stream));}
template<class T>static std::vector<T>get(Device&d,T*p,size_t n){std::vector<T>v(n);hip(hipMemcpyAsync(v.data(),p,n*sizeof(T),hipMemcpyDeviceToHost,d.stream));hip(hipStreamSynchronize(d.stream));return v;}
template<class T>static void retain(gzFile f,unsigned test,unsigned n,unsigned slot,const std::vector<T>&a,const std::vector<T>&b,size_t active){
 require(a.size()==b.size(),"Array sizes differ");
 uint64_t h[]={test,n,slot,sizeof(T),a.size()};require(gzwrite(f,h,sizeof(h))==int(sizeof(h)),"Header write");
 for(size_t i=0;i<a.size()*sizeof(T);i+=16384){unsigned z=unsigned(std::min(size_t(16384),a.size()*sizeof(T)-i));require(gzwrite(f,reinterpret_cast<const char*>(a.data())+i,z)==int(z)&&gzwrite(f,reinterpret_cast<const char*>(b.data())+i,z)==int(z),"Array write");}
 if(std::memcmp(a.data(),b.data(),a.size()*sizeof(T))) {
  for(size_t j=0;j<a.size();++j)if(std::memcmp(&a[j],&b[j],sizeof(T))) {
   std::fprintf(stderr,"Mismatch case=%u rows=%u slot=%u width=%zu index=%zu a=",test,n,slot,sizeof(T),j);
   for(size_t k=0;k<sizeof(T);++k)std::fprintf(stderr,"%02x",reinterpret_cast<const unsigned char*>(&a[j])[k]);
   std::fputs(" b=",stderr);for(size_t k=0;k<sizeof(T);++k)std::fprintf(stderr,"%02x",reinterpret_cast<const unsigned char*>(&b[j])[k]);std::fputc('\n',stderr);break;
  }
  require(false,"Complete arrays differ");
 }
 for(size_t i=0;i<a.size();++i){if(i<G||i>=G+active){auto*p=reinterpret_cast<const unsigned char*>(&a[i]);for(size_t j=0;j<sizeof(T);++j)require(p[j]==0xa5,"Guard changed");}
  else if constexpr(sizeof(T)==4)require(std::isfinite(a[i]),"Nonfinite F32");else require((a[i]&0x7c00)!=0x7c00,"Nonfinite F16");}
 auto bad=b;reinterpret_cast<unsigned char*>(bad.data()+G+active/2)[0]^=1;require(std::memcmp(a.data(),bad.data(),a.size()*sizeof(T))!=0,"Negative control accepted");
}
static void launch(bool next,float*r,const float*b,float*i,const float*g,float*x,uint16_t*h,const float*w,unsigned n,hipStream_t s){
 if(next)require(lie_hip_qwen_hc_combine_next_inject(r,b,i,g,x,h,w,i,n,H,4,3,1e-6f,s),"Candidate binding refused");
 else {
  hipLaunchKernelGGL((hc_parent_oracle::HcParentF32HalfKernel<true>),dim3(n),dim3(256),0,s,r,b,i,3,g,x,reinterpret_cast<__half*>(h),unsigned(H),1e-6f);
  hipLaunchKernelGGL((lie::qwen_hip::hc_mix::HcMixEpilogueVec4Kernel<float,false>),dim3(n,3),dim3(256),0,s,x,nullptr,w,nullptr,i,unsigned(H));
 }
 hip(hipGetLastError());
}
int main(int argc,char**argv){
 if(argc==2&&!std::strcmp(argv[1],"--build-info")){std::puts("{\"operator\":\"hc-next-inject\",\"target\":\"gfx1151\",\"model_inference\":false,\"parts\":3,\"publications\":[\"residual\",\"norm_f32\",\"norm_f16\",\"next_inject\"]}");return 0;}
 if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
 gzFile arrays=nullptr;
 try{
  hipDeviceProp_t prop{};hip(hipGetDeviceProperties(&prop,0));require(!std::strncmp(prop.gcnArchName,"gfx1151",7)&&prop.warpSize==32,"Target mismatch");
  arrays=gzopen(argv[2],"wb1x");require(arrays,"Array file exists/unavailable");unsigned test=0;
  for(unsigned n:{16u,17u,31u,32u,95u,96u,127u,128u,257u,1024u,2047u,2048u,2049u}){
   Device d;d.buffers.reserve(14);hip(hipStreamCreateWithFlags(&d.stream,hipStreamNonBlocking));hip(hipEventCreate(&d.begin));hip(hipEventCreate(&d.end));
   std::vector<float>initial(size_t(n)*D+2*G),block(size_t(n)*H+2*G),gamma(D+2*G),weights(4*D+2*G),inject(size_t(n)*12+2*G),empty(initial.size());
   std::vector<uint16_t>empty_half(initial.size());
   for(auto*v:{&initial,&block,&gamma,&weights,&inject,&empty})std::memset(v->data(),0xa5,v->size()*4);
   std::memset(empty_half.data(),0xa5,empty_half.size()*2);uint32_t seed=139+test*617;
   for(size_t j=G;j<initial.size()-G;++j)initial[j]=random(seed);
   for(size_t j=G;j<block.size()-G;++j)block[j]=random(seed)*.125f;
   for(size_t j=G;j<gamma.size()-G;++j)gamma[j]=1+random(seed)*.25f;
   for(size_t j=G;j<weights.size()-G;++j)weights[j]=float(int(rng(seed)%65)-32)/1024.f;
   for(size_t j=G;j<inject.size()-G;++j)inject[j]=random(seed)*.125f;
   auto*b=d.take<float>(block.size()),*g=d.take<float>(gamma.size()),*w=d.take<float>(weights.size()),*start=d.take<float>(initial.size()),*is=d.take<float>(inject.size());
   put(d,b,block);put(d,g,gamma);put(d,w,weights);put(d,start,initial);put(d,is,inject);
   float*r[2],*x[2],*i[2];uint16_t*h[2];
   for(unsigned v=0;v<2;++v){r[v]=d.take<float>(initial.size());x[v]=d.take<float>(empty.size());i[v]=d.take<float>(inject.size());h[v]=d.take<uint16_t>(empty_half.size());put(d,r[v],initial);put(d,x[v],empty);put(d,i[v],inject);put(d,h[v],empty_half);}
   for(unsigned pass=0;pass<2;++pass){for(unsigned v=0;v<2;++v)launch(v,r[v]+G,b+G,i[v]+G,g+G,x[v]+G,h[v]+G,w+G,n,d.stream);
    retain(arrays,test,n,pass*4,get(d,r[0],initial.size()),get(d,r[1],initial.size()),size_t(n)*D);
    retain(arrays,test,n,pass*4+1,get(d,x[0],empty.size()),get(d,x[1],empty.size()),size_t(n)*D);
    retain(arrays,test,n,pass*4+2,get(d,h[0],empty_half.size()),get(d,h[1],empty_half.size()),size_t(n)*D);
    retain(arrays,test,n,pass*4+3,get(d,i[0],inject.size()),get(d,i[1],inject.size()),size_t(n)*12);
   }
   std::printf("{\"case\":%u,\"rows\":%u,\"continuations\":2,\"array_pairs\":8,\"exact\":true}\n",test,n);std::fflush(stdout);
   if(n==2048)for(unsigned trial=0;trial<8;++trial)for(unsigned index=0;index<2;++index){unsigned v=(trial+index)&1u;
    hip(hipMemcpyAsync(r[v],start,initial.size()*4,hipMemcpyDeviceToDevice,d.stream));hip(hipMemcpyAsync(i[v],is,inject.size()*4,hipMemcpyDeviceToDevice,d.stream));
    hip(hipEventRecord(d.begin,d.stream));for(unsigned rep=0;rep<4;++rep)launch(v,r[v]+G,b+G,i[v]+G,g+G,x[v]+G,h[v]+G,w+G,n,d.stream);
    hip(hipEventRecord(d.end,d.stream));hip(hipEventSynchronize(d.end));float ms;hip(hipEventElapsedTime(&ms,d.begin,d.end));
    std::printf("{\"timing_trial\":%u,\"warmup\":%s,\"fused\":%s,\"calls\":4,\"milliseconds\":%.9g}\n",trial,trial<2?"true":"false",v?"true":"false",double(ms));
   }
   d.close();++test;
  }
  require(gzclose(arrays)==Z_OK,"Archive close");arrays=nullptr;
  std::printf("{\"passed\":true,\"cases\":%u,\"array_pairs\":%u,\"negative_controls\":%u,\"model_inference\":false}\n",test,test*8,test*8);return 0;
 }catch(const std::exception&e){if(arrays)gzclose(arrays);std::fprintf(stderr,"HC qualification failed: %s\n",e.what());return 1;}
}
