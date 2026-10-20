// SPDX-License-Identifier: MIT
// Fixed synthetic HC operands. Numerical parity and component latency only.
#include "lie/hip_qwen_hc.h"
#include <hip/hip_runtime_api.h>
#include <zlib.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>
static void require(bool ok,const char* msg){if(!ok)throw std::runtime_error(msg);}
static void hip(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
constexpr size_t G=16,H=2560,D=4*H,N=2049;
constexpr unsigned Rows[]={16,17,31,32,95,96,127,128,257,1024,2047,2048,2049,2048,2048,2048,2048};
struct Owned {
 std::vector<void*> buffers;std::vector<hipGraph_t> graphs;std::vector<hipGraphExec_t> execs;
 hipStream_t stream=nullptr;hipEvent_t begin=nullptr,end=nullptr;
 template<class T>T* take(size_t n){void*p=nullptr;hip(hipMalloc(&p,n*sizeof(T)));buffers.push_back(p);return static_cast<T*>(p);}
 bool close(){bool ok=hipDeviceSynchronize()==hipSuccess;
  for(auto e:execs)if(hipGraphExecDestroy(e)!=hipSuccess)ok=false;
  for(auto g:graphs)if(hipGraphDestroy(g)!=hipSuccess)ok=false;
  if(begin&&hipEventDestroy(begin)!=hipSuccess)ok=false;
  if(end&&hipEventDestroy(end)!=hipSuccess)ok=false;
  if(stream&&hipStreamDestroy(stream)!=hipSuccess)ok=false;
  for(void*p:buffers)if(hipFree(p)!=hipSuccess)ok=false;return ok;}
};
static uint32_t rng(uint32_t&x){x^=x<<13;x^=x>>17;x^=x<<5;return x;}
static float random(uint32_t&x){return float(int(rng(x)%65537)-32768)/65536;}
template<class T>static void put(Owned&o,T*d,const std::vector<T>&v){hip(hipMemcpyAsync(d,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice,o.stream));hip(hipStreamSynchronize(o.stream));}
template<class T>static std::vector<T>get(Owned&o,T*d,size_t count){std::vector<T>v(count);hip(hipMemcpyAsync(v.data(),d,count*sizeof(T),hipMemcpyDeviceToHost,o.stream));hip(hipStreamSynchronize(o.stream));return v;}
static double half(uint16_t v){unsigned e=(v>>10)&31,m=v&1023;double x=e?std::ldexp(1.+m/1024.,int(e)-15):std::ldexp(double(m),-24);return v&0x8000?-x:x;}
static void hex(std::FILE*f,const void*p,size_t n){auto*b=static_cast<const unsigned char*>(p);for(size_t i=0;i<n;++i)std::fprintf(f,"%02x",b[i]);}
static void gz(gzFile f,const void*p,size_t n){require(n<=16384&&gzwrite(f,p,unsigned(n))==int(n),"Array write failed");}
template<class T>static void retain(gzFile f,unsigned trial,unsigned n,unsigned slot,const std::vector<T>&a,const std::vector<T>&b){
 require(a.size()==b.size(),"Array sizes differ");uint64_t header[]={trial,n,slot,sizeof(T),a.size()};gz(f,header,sizeof(header));
 const auto*pa=reinterpret_cast<const unsigned char*>(a.data());const auto*pb=reinterpret_cast<const unsigned char*>(b.data());
 for(size_t i=0;i<a.size()*sizeof(T);i+=16384){size_t z=std::min(size_t(16384),a.size()*sizeof(T)-i);gz(f,pa+i,z);gz(f,pb+i,z);}
}
template<class T>static void compare(const std::vector<T>&a,const std::vector<T>&b,size_t active){
 require(a.size()==b.size()&&!std::memcmp(a.data(),b.data(),a.size()*sizeof(T)),"Complete outputs differ");
 for(size_t i=0;i<a.size();++i){
  if(i<G||i>=G+active){const auto*p=reinterpret_cast<const unsigned char*>(&a[i]);for(unsigned j=0;j<sizeof(T);++j)require(p[j]==0xa5,"Guard or tail changed");}
  else if constexpr(sizeof(T)==4)require(std::isfinite(a[i]),"Nonfinite/unwritten F32");
  else require((a[i]&0x7c00)!=0x7c00,"Nonfinite/unwritten F16");
 }
}
static void launch(bool wave,float*r,const float*b,const float*i,unsigned parts,const float*g,float*x,uint16_t*h,unsigned n,float eps,hipStream_t stream){
 auto fn=wave?lie_hip_qwen_hc_combine_f32_half_wave_scale:lie_hip_qwen_hc_combine_f32_half_native;
 require(fn(r+G,b+G,i+G,parts,g+G,x+G,h+G,n,H,4,eps,stream),"HC route refused");hip(hipGetLastError());
}
static void witness(std::FILE*f,unsigned trial,unsigned n,unsigned parts,unsigned repeats,float eps,
 const std::vector<float>&initial,const std::vector<float>&block,const std::vector<float>&inject,const std::vector<float>&gamma,
 const std::vector<float>&res,const std::vector<float>&norm,const std::vector<uint16_t>&norm_half){
 for(unsigned sample=0;sample<8;++sample){unsigned token=sample<4?0:n-1,stream=sample%4,col=(sample*397)%H;
  size_t at=G+size_t(token)*D+stream*H;
  double logit=0;for(unsigned p=0;p<parts;++p)logit+=inject[G+(size_t(token)*4+stream)*parts+p];
  double weight=2/(1+std::exp(-logit/4));std::vector<double>rr(H);double sq=0;
  for(unsigned j=0;j<H;++j){rr[j]=initial[at+j]+repeats*double(block[G+size_t(token)*H+j])*weight;sq+=rr[j]*rr[j];}
  double ref=rr[col]/std::sqrt(sq/H+eps)*gamma[G+stream*H+col];
  require(std::abs(double(res[at+col])-rr[col])<=2e-5+2e-5*std::abs(rr[col]),"FP64 residual witness");
  require(std::abs(double(norm[at+col])-ref)<=2e-5+2e-5*std::abs(ref),"FP64 normalized witness");
  require(std::abs(half(norm_half[at+col])-ref)<=2e-5+0.001*std::abs(ref),"FP64 half witness");
  std::fprintf(f,"{\"case\":%u,\"sample\":%u,\"token\":%u,\"stream\":%u,\"col\":%u,\"parts\":%u,\"repeats\":%u,\"eps_bits\":%u,\"gamma_bits\":%u,\"res_bits\":%u,\"norm_bits\":%u,\"half_bits\":%u,\"initial_hex\":\"",trial,sample,token,stream,col,parts,repeats,std::bit_cast<uint32_t>(eps),std::bit_cast<uint32_t>(gamma[G+stream*H+col]),std::bit_cast<uint32_t>(res[at+col]),std::bit_cast<uint32_t>(norm[at+col]),unsigned(norm_half[at+col]));
  hex(f,initial.data()+at,H*4);std::fputs("\",\"block_hex\":\"",f);hex(f,block.data()+G+size_t(token)*H,H*4);
  std::fputs("\",\"inject_hex\":\"",f);hex(f,inject.data()+G+(size_t(token)*4+stream)*parts,parts*4);std::fputs("\"}\n",f);
 }
 require(!std::ferror(f),"Witness write failed");
}
int main(int argc,char**argv){
 if(argc==2&&!std::strcmp(argv[1],"--build-info")){std::puts("{\"operator\":\"hc-wave-scale\",\"schedule\":1,\"synthetic\":true,\"target\":\"gfx1151\",\"model_inference\":false,\"calls_per_graph\":4,\"conditioning_graphs\":2,\"reset_stream\":\"work-stream\"}");return 0;}
 if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
 Owned o;gzFile arrays=nullptr;std::FILE*wf=nullptr;bool complete=false;unsigned cases=0,refusals=0;
 try{
  o.buffers.reserve(10);o.graphs.reserve(2);o.execs.reserve(2);
  hipDeviceProp_t prop{};hip(hipGetDeviceProperties(&prop,0));require(!std::strncmp(prop.gcnArchName,"gfx1151",7)&&prop.warpSize==32,"Unexpected device");
  hip(hipStreamCreateWithFlags(&o.stream,hipStreamNonBlocking));hip(hipEventCreate(&o.begin));hip(hipEventCreate(&o.end));
  arrays=gzopen(argv[2],"wb1x");require(arrays,"Cannot open arrays");std::string wn=std::string(argv[2])+".witness.jsonl";wf=std::fopen(wn.c_str(),"wx");require(wf,"Cannot open witnesses");
  auto*b=o.take<float>(N*H+2*G);auto*i=o.take<float>(N*4*10+2*G);auto*g=o.take<float>(D+2*G);
  float*r[2]={o.take<float>(N*D+2*G),o.take<float>(N*D+2*G)},*x[2]={o.take<float>(N*D+2*G),o.take<float>(N*D+2*G)};
  uint16_t*h[2]={o.take<uint16_t>(N*D+2*G),o.take<uint16_t>(N*D+2*G)};
  for(unsigned bad=0;bad<15;++bad){
   float*rr=r[0]+G;const float*bb=b+G,*ii=i+G,*gg=g+G;float*xx=x[0]+G;void*hh=h[0]+G;unsigned n=2048,hidden=H,streams=4,parts=3;
   switch(bad){case 0:rr=nullptr;break;case 1:bb=nullptr;break;case 2:ii=nullptr;break;case 3:gg=nullptr;break;case 4:xx=nullptr;break;case 5:hh=nullptr;break;case 6:n=15;break;case 7:n=8193;break;case 8:hidden=1280;break;case 9:streams=3;break;case 10:parts=0;break;case 11:++rr;break;case 12:++bb;break;case 13:++xx;break;case 14:hh=h[0]+G+1;break;}
   require(!lie_hip_qwen_hc_combine_f32_half_wave_scale(rr,bb,ii,parts,gg,xx,hh,n,hidden,streams,1e-6f,o.stream),"Invalid binding accepted");++refusals;
  }
  for(unsigned trial=0;trial<std::size(Rows);++trial){
   unsigned n=Rows[trial],parts=trial>=13?3:(trial%3==0?1:trial%3==1?3:10),repeats=trial>=13?4:1;
   float eps=trial>=13?1e-6f:(trial%3==0?1e-6f:trial%3==1?1e-5f:1e-4f);
   std::vector<float>initial(N*D+2*G),block(N*H+2*G),inject(N*4*10+2*G),gamma(D+2*G);
   for(auto*v:{&initial,&block,&inject,&gamma})std::memset(v->data(),0xa5,v->size()*4);
   uint32_t seed=0x93521227u+trial;unsigned pattern=trial%7;
   for(size_t a=0;a<size_t(n)*D;++a){float v=random(seed);if(pattern==0)v=0;if(pattern==2)v=float(int(a%127)-63)*0.03125f;if(pattern==3)v*=1e-8f;if(pattern==4)v=std::copysign(0.f,v);if(pattern==5)v*=1000;initial[G+a]=v;}
   for(size_t a=0;a<size_t(n)*H;++a){float v=random(seed);if(pattern==0||pattern==4)v=0;if(pattern==3)v*=1e-8f;if(pattern==5)v*=1000;block[G+a]=v;}
   for(size_t a=0;a<size_t(n)*4*parts;++a)inject[G+a]=random(seed)*(pattern==6?16:0.25f);
   for(size_t a=0;a<D;++a)gamma[G+a]=1+random(seed);
   put(o,b,block);put(o,i,inject);put(o,g,gamma);
   auto reset=[&](unsigned arm){put(o,r[arm],initial);hip(hipMemsetAsync(x[arm],0xa5,(N*D+2*G)*4,o.stream));hip(hipMemsetAsync(h[arm],0xa5,(N*D+2*G)*2,o.stream));hip(hipMemsetD32Async(x[arm]+G,0x7fc12345,size_t(n)*D,o.stream));hip(hipMemsetD16Async(h[arm]+G,0x7e55,size_t(n)*D,o.stream));};
   if(trial==13){for(unsigned arm=0;arm<2;++arm){hipGraph_t graph=nullptr;hipGraphExec_t exec=nullptr;hip(hipStreamBeginCapture(o.stream,hipStreamCaptureModeThreadLocal));for(unsigned c=0;c<4;++c)launch(arm,r[arm],b,i,3,g,x[arm],h[arm],2048,1e-6f,o.stream);hip(hipStreamEndCapture(o.stream,&graph));o.graphs.push_back(graph);hip(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));o.execs.push_back(exec);}}
   for(unsigned arm=0;arm<2;++arm){reset(arm);if(trial>=13)hip(hipGraphLaunch(o.execs[arm],o.stream));else launch(arm,r[arm],b,i,parts,g,x[arm],h[arm],n,eps,o.stream);hip(hipStreamSynchronize(o.stream));}
   auto ra=get(o,r[0],N*D+2*G),rb=get(o,r[1],N*D+2*G),xa=get(o,x[0],N*D+2*G),xb=get(o,x[1],N*D+2*G);auto ha=get(o,h[0],N*D+2*G),hb=get(o,h[1],N*D+2*G);
   retain(arrays,trial,n,0,ra,rb);retain(arrays,trial,n,1,xa,xb);retain(arrays,trial,n,2,ha,hb);
   compare(ra,rb,n*D);compare(xa,xb,n*D);compare(ha,hb,n*D);
   if(!trial){auto corrupt=xa;corrupt[G]=1;bool caught=false;try{compare(xa,corrupt,n*D);}catch(...){caught=true;}require(caught,"Negative control missed");}
   witness(wf,trial,n,parts,repeats,eps,initial,block,inject,gamma,ra,xa,ha);
   for(auto pair:{std::pair{b,&block},std::pair{i,&inject},std::pair{g,&gamma}}){auto copy=get(o,pair.first,pair.second->size());require(!std::memcmp(copy.data(),pair.second->data(),copy.size()*4),"Input modified");}
   ++cases;std::printf("{\"case\":%u,\"rows\":%u,\"parts\":%u,\"repeats\":%u,\"exact_bits\":true,\"guards\":true,\"finite\":true,\"immutable_inputs\":true,\"arrays\":3}\n",trial,n,parts,repeats);std::fflush(stdout);
   if(trial==15){for(unsigned round=0;round<8;++round){float elapsed[2]{};
     for(unsigned order=0;order<2;++order){unsigned arm=(round+order)%2;reset(arm);for(unsigned c=0;c<2;++c)hip(hipGraphLaunch(o.execs[arm],o.stream));hip(hipStreamSynchronize(o.stream));reset(arm);hip(hipEventRecord(o.begin,o.stream));hip(hipGraphLaunch(o.execs[arm],o.stream));hip(hipEventRecord(o.end,o.stream));hip(hipEventSynchronize(o.end));hip(hipEventElapsedTime(elapsed+arm,o.begin,o.end));require(elapsed[arm]>0&&std::isfinite(elapsed[arm]),"Invalid event time");}
     std::printf("{\"timing_round\":%u,\"warmup\":%s,\"first\":%u,\"calls\":4,\"conditioning_graphs\":2,\"native_ms\":%.9g,\"candidate_ms\":%.9g}\n",round,round<2?"true":"false",round%2,elapsed[0],elapsed[1]);std::fflush(stdout);
   }}
  }
  complete=true;
 }catch(const std::exception&e){std::fprintf(stderr,"HC wave-scale qualification failed: %s\n",e.what());}
 bool archive_closed=arrays&&gzclose(arrays)==Z_OK;bool witness_closed=wf&&std::fclose(wf)==0;bool closed=o.close();
 bool passed=complete&&archive_closed&&witness_closed&&closed;
 std::printf("{\"complete\":%s,\"cases\":%u,\"refusals\":%u,\"closed\":%s,\"archive_closed\":%s,\"witness_closed\":%s,\"performance_assessed\":true}\n",complete?"true":"false",cases,refusals,closed?"true":"false",archive_closed?"true":"false",witness_closed?"true":"false");return passed?0:1;
}
