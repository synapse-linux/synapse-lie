// SPDX-License-Identifier: MIT
// Synthetic primitive qualification; no model forward or model-file access.
#include "../../kernels/hip/qwen_flash/recurrent.hpp"
#include "gdn-window-parent.hpp"
#include <zlib.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
using namespace lie::qwen_hip::recurrent;
static void require(bool b,const char*m){if(!b)throw std::runtime_error(m);}
static void hip(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
static uint32_t rng(uint32_t&x){x^=x<<13;x^=x>>17;x^=x<<5;return x;}
static float random(uint32_t&x){return float(int(rng(x)%65537)-32768)/327680.f;}
constexpr size_t Guard=16;
struct Device {
 std::vector<float*> allocated;
 hipStream_t stream{};
 hipEvent_t begin{},end{};
 float* take(size_t n){float*p;hip(hipMalloc(&p,n*4));allocated.push_back(p);return p;}
 void close(){hip(hipStreamSynchronize(stream));for(auto*p:allocated)hip(hipFree(p));
  hip(hipEventDestroy(begin));hip(hipEventDestroy(end));hip(hipStreamDestroy(stream));allocated.clear();}
 ~Device(){for(auto*p:allocated)hipFree(p);}
};
static void put(Device&d,float*p,const std::vector<float>&v){hip(hipMemcpyAsync(p,v.data(),v.size()*4,hipMemcpyHostToDevice,d.stream));hip(hipStreamSynchronize(d.stream));}
static std::vector<float> get(Device&d,float*p,size_t n){std::vector<float>v(n);hip(hipMemcpyAsync(v.data(),p,n*4,hipMemcpyDeviceToHost,d.stream));hip(hipStreamSynchronize(d.stream));return v;}
static bool equal(const std::vector<float>&a,const std::vector<float>&b){return a.size()==b.size()&&!std::memcmp(a.data(),b.data(),a.size()*4);}
static void checked(const std::vector<float>&a,const std::vector<float>&b,size_t active){
 require(equal(a,b),"Complete arrays differ");
 for(size_t i=0;i<a.size();++i){if(i<Guard||i>=Guard+active)require(std::bit_cast<uint32_t>(a[i])==0xa5a5a5a5u,"Guard changed");else require(std::isfinite(a[i]),"Nonfinite active output");}
}
static void retain(gzFile f,unsigned test,unsigned n,unsigned slot,const std::vector<float>&a,const std::vector<float>&b){
 uint64_t h[]={test,n,slot,4,a.size()};require(gzwrite(f,h,sizeof(h))==int(sizeof(h)),"Header write");
 for(size_t offset=0;offset<a.size();offset+=4096){unsigned bytes=unsigned(std::min(size_t(4096),a.size()-offset)*4);
  require(gzwrite(f,a.data()+offset,bytes)==int(bytes)&&gzwrite(f,b.data()+offset,bytes)==int(bytes),"Array write");}
}
static void launch(unsigned variant,const float*c,const float*q,const float*a,float*s,float*y,unsigned n,unsigned kh,unsigned vh,hipStream_t stream){
 if(variant==0){hipLaunchKernelGGL(gdn_parent_oracle::GdnParentWindow4Kernel,dim3(2,vh),dim3(256),0,stream,c,q,a,s,y,n,kh,vh);}
 else if(variant==4){hipLaunchKernelGGL((GdnRowSplitKernel<4>),dim3(2,vh),dim3(256),0,stream,c,q,a,s,y,n,kh,vh);}
 else {hipLaunchKernelGGL((GdnRowSplitKernel<8>),dim3(2,vh),dim3(256),0,stream,c,q,a,s,y,n,kh,vh);}
 hip(hipGetLastError());
}
int main(int argc,char**argv){
 if(argc==2&&!std::strcmp(argv[1],"--build-info")){std::puts("{\"operator\":\"gdn-window8\",\"target\":\"gfx1151\",\"model_inference\":false,\"control_window\":4,\"candidate_window\":8}");return 0;}
 if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
 gzFile arrays=nullptr;
 try{
  hipDeviceProp_t prop{};hip(hipGetDeviceProperties(&prop,0));require(!std::strncmp(prop.gcnArchName,"gfx1151",7)&&prop.warpSize==32,"Target mismatch");
  arrays=gzopen(argv[2],"wb1x");require(arrays,"Array file exists/unavailable");
  unsigned test=0,negative=0;
  for(unsigned vh:{1u,48u})for(unsigned n:{1u,3u,4u,5u,7u,8u,9u,15u,16u,17u,31u,32u,33u,2047u,2048u,2049u}){
   const unsigned kh=vh==48?16:1,channels=(2*kh+vh)*128;
   const size_t sn=size_t(vh)*128*128,yn=size_t(n)*vh*128;
   Device d;d.allocated.reserve(10);hip(hipStreamCreateWithFlags(&d.stream,hipStreamNonBlocking));hip(hipEventCreate(&d.begin));hip(hipEventCreate(&d.end));
   std::vector<float>conv(size_t(n)*channels),sc(size_t(n)*kh*3),ab(size_t(n)*vh*2),initial(sn+2*Guard),empty(yn+2*Guard);
   std::memset(initial.data(),0xa5,initial.size()*4);std::memset(empty.data(),0xa5,empty.size()*4);
   uint32_t seed=7919+test*101;
   for(auto&v:conv)v=random(seed);
   for(unsigned t=0;t<n;++t){for(unsigned h=0;h<kh;++h){size_t i=(size_t(t)*kh+h)*3;sc[i]=0.7f+random(seed);sc[i+1]=0.6f+random(seed);sc[i+2]=random(seed);}
    for(unsigned h=0;h<vh;++h){size_t i=(size_t(t)*vh+h)*2;ab[i]=0.97f+random(seed)*.05f;ab[i+1]=.2f+random(seed);}}
   for(size_t i=0;i<sn;++i)initial[i+Guard]=random(seed);
   auto*c=d.take(conv.size());auto*q=d.take(sc.size());auto*a=d.take(ab.size());auto*start=d.take(initial.size());
   put(d,c,conv);put(d,q,sc);put(d,a,ab);put(d,start,initial);
   float*s[3],*y[3];for(unsigned j=0;j<3;++j){s[j]=d.take(initial.size());y[j]=d.take(empty.size());put(d,s[j],initial);put(d,y[j],empty);}
   const unsigned variants[]={0,4,8};
   // Continuation uses the final state from the first call, including tails.
   for(unsigned pass=0;pass<2;++pass){
    for(unsigned j=0;j<3;++j)launch(variants[j],c,q,a,s[j]+Guard,y[j]+Guard,n,kh,vh,d.stream);
    auto state=get(d,s[0],initial.size()),out=get(d,y[0],empty.size());
    for(unsigned j=1;j<3;++j){auto sj=get(d,s[j],initial.size()),yj=get(d,y[j],empty.size());checked(state,sj,sn);checked(out,yj,yn);
     retain(arrays,test,n,pass*4+(j-1)*2,state,sj);retain(arrays,test,n,pass*4+(j-1)*2+1,out,yj);}
    auto bad=out;bad[Guard+yn/2]=std::bit_cast<float>(std::bit_cast<uint32_t>(bad[Guard+yn/2])^1u);require(!equal(out,bad),"Negative control accepted");++negative;
   }
   std::printf("{\"case\":%u,\"rows\":%u,\"kh\":%u,\"vh\":%u,\"continuations\":2,\"exact\":true}\n",test,n,kh,vh);std::fflush(stdout);
   if(n==2048&&vh==48){
    for(unsigned trial=0;trial<8;++trial)for(unsigned index=0;index<2;++index){unsigned j=1+((trial+index)&1u);
     hip(hipMemcpyAsync(s[j],start,initial.size()*4,hipMemcpyDeviceToDevice,d.stream));
     hip(hipEventRecord(d.begin,d.stream));for(unsigned rep=0;rep<4;++rep)launch(variants[j],c,q,a,s[j]+Guard,y[j]+Guard,n,kh,vh,d.stream);
     hip(hipEventRecord(d.end,d.stream));hip(hipEventSynchronize(d.end));float ms;hip(hipEventElapsedTime(&ms,d.begin,d.end));
     std::printf("{\"timing_trial\":%u,\"warmup\":%s,\"window\":%u,\"calls\":4,\"milliseconds\":%.9g}\n",trial,trial<2?"true":"false",variants[j],double(ms));}
    // Timing did not change the comparison contract: reset and replay.
    for(unsigned j=0;j<3;++j){put(d,s[j],initial);launch(variants[j],c,q,a,s[j]+Guard,y[j]+Guard,n,kh,vh,d.stream);}
    auto st=get(d,s[0],initial.size()),out=get(d,y[0],empty.size());
    for(unsigned j=1;j<3;++j){checked(st,get(d,s[j],initial.size()),sn);checked(out,get(d,y[j],empty.size()),yn);}
   }
   d.close();++test;
  }
  require(gzclose(arrays)==Z_OK,"Array close");arrays=nullptr;
  std::printf("{\"passed\":true,\"cases\":%u,\"negative_controls\":%u,\"array_pairs\":%u,\"model_inference\":false}\n",test,negative,test*8);return 0;
 }catch(const std::exception&e){if(arrays)gzclose(arrays);std::fprintf(stderr,"GDN qualification failed: %s\n",e.what());return 1;}
}
