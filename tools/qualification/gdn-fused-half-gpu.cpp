// SPDX-License-Identifier: MIT
// Complete convolved GDN comparison; no model inference or source model access.
#include "lie/hip_qwen_recurrent.h"
#include <hip/hip_runtime_api.h>
#include <zlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
static void require(bool b,const char*m){if(!b)throw std::runtime_error(m);}
static void hip(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
constexpr unsigned G=16,KH=16,VH=48,D=128,C=10240,Stride=16384,MaxN=2049;
constexpr size_t State=size_t(VH)*D*D,Hist=3*C;
static uint32_t rng(uint32_t&x){x^=x<<13;x^=x>>17;x^=x<<5;return x;}
static float random(uint32_t&x){return float(int(rng(x)%65537)-32768)/327680.f;}
struct Owned {
 std::vector<void*>buffers;hipStream_t stream{};std::vector<hipGraph_t>graphs;
 std::vector<hipGraphExec_t>execs;std::vector<hipEvent_t>events;
 template<class T>T*take(size_t n){void*p=nullptr;hip(hipMalloc(&p,n*sizeof(T)));buffers.push_back(p);return static_cast<T*>(p);}
 bool close(){bool ok=hipDeviceSynchronize()==hipSuccess;
  for(auto e:events)if(hipEventDestroy(e)!=hipSuccess)ok=false;
  for(auto e:execs)if(hipGraphExecDestroy(e)!=hipSuccess)ok=false;
  for(auto g:graphs)if(hipGraphDestroy(g)!=hipSuccess)ok=false;
  if(stream&&hipStreamDestroy(stream)!=hipSuccess)ok=false;
  for(auto p:buffers)if(hipFree(p)!=hipSuccess)ok=false;return ok;}
};
template<class T>static std::vector<T>blank(size_t n){std::vector<T>v(n);std::memset(v.data(),0xff,v.size()*sizeof(T));return v;}
template<class T>static void put(T*d,const std::vector<T>&v){hip(hipMemcpy(d,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));}
template<class T>static std::vector<T>get(const T*d,size_t n){std::vector<T>v(n);hip(hipMemcpy(v.data(),d,v.size()*sizeof(T),hipMemcpyDeviceToHost));return v;}
template<class T>static bool equal(const std::vector<T>&a,const std::vector<T>&b){return a.size()==b.size()&&!std::memcmp(a.data(),b.data(),a.size()*sizeof(T));}
template<class T>static void exact(const char*name,const std::vector<T>&a,const std::vector<T>&b){
 require(a.size()==b.size(),"Array length differs");
 for(size_t i=0;i<a.size();++i)if(std::memcmp(&a[i],&b[i],sizeof(T))){
  uint64_t left=0,right=0;std::memcpy(&left,&a[i],sizeof(T));std::memcpy(&right,&b[i],sizeof(T));
  std::fprintf(stderr,"Array %s differs at element %zu: parent=0x%llx candidate=0x%llx\n",name,i,static_cast<unsigned long long>(left),static_cast<unsigned long long>(right));
  throw std::runtime_error("Complete arrays differ");
 }
}
static void bytes(gzFile f,const void*p,size_t n){require(gzwrite(f,p,unsigned(n))==int(n),"Archive write failed");}
template<class T>static void single(gzFile f,const std::vector<T>&v){uint64_t h[2]={sizeof(T),v.size()};bytes(f,h,sizeof(h));bytes(f,v.data(),v.size()*sizeof(T));}
template<class T>static void pair(gzFile f,const std::vector<T>&a,const std::vector<T>&b){require(a.size()==b.size(),"Pair length");uint64_t h[2]={sizeof(T),a.size()};bytes(f,h,sizeof(h));for(size_t off=0;off<a.size();off+=4096){size_t n=std::min<size_t>(4096,a.size()-off)*sizeof(T);bytes(f,a.data()+off,n);bytes(f,b.data()+off,n);}}
template<class T>static void guards(const std::vector<T>&v,size_t active){const auto*raw=reinterpret_cast<const unsigned char*>(v.data());for(size_t i=0;i<G*sizeof(T);++i)require(raw[i]==255,"Prefix guard");for(size_t i=(G+active)*sizeof(T);i<v.size()*sizeof(T);++i)require(raw[i]==255,"Tail/inactive guard");}
struct Inputs {std::vector<float>qkv,conv,ab,a,dt,norm,state,history;};
struct Host {std::vector<float>state,history,qn,kn,raw;std::vector<uint16_t>out;};
struct Bank {
 Inputs in;float*qkv{},*ab{},*a{},*dt{},*norm{};
 std::array<lie_qwen_gdn_bindings,2>b{};
 std::array<hipGraphExec_t,2>exec{};
 Host reference;
 unsigned n=0;
};
static Inputs generate(unsigned n,unsigned salt){
 Inputs v;uint32_t seed=0x614387u+salt*317;
 v.qkv=blank<float>(size_t(n)*Stride+2*G);v.conv=blank<float>(size_t(n)*C+Hist+2*G);
 v.ab=blank<float>(size_t(n)*VH*2+2*G);v.a=blank<float>(VH+2*G);v.dt=v.a;v.norm=blank<float>(D+2*G);
 v.state=blank<float>(State+2*G);v.history=blank<float>(Hist+2*G);
 for(size_t i=G;i<v.qkv.size()-G;++i)v.qkv[i]=random(seed);
 for(size_t i=G;i<G+size_t(n)*C;++i)v.conv[i]=random(seed);
 for(size_t i=G;i<v.ab.size()-G;++i)v.ab[i]=random(seed);
 for(unsigned h=0;h<VH;++h){v.a[G+h]=-2.f+random(seed);v.dt[G+h]=random(seed);}
 for(unsigned i=0;i<D;++i)v.norm[G+i]=1.f+random(seed);
 for(size_t i=G;i<v.state.size()-G;++i)v.state[i]=random(seed);
 for(size_t i=G;i<v.history.size()-G;++i)v.history[i]=random(seed);
 return v;
}
static Bank make(Owned&o,unsigned n,unsigned salt){
 Bank k;k.n=n;k.in=generate(n,salt);
 auto take=[&](const std::vector<float>&v){auto*p=o.take<float>(v.size());put(p,v);return p;};
 k.qkv=take(k.in.qkv);k.ab=take(k.in.ab);k.a=take(k.in.a);k.dt=take(k.in.dt);k.norm=take(k.in.norm);
 for(unsigned m=0;m<2;++m){auto&b=k.b[m];b.qkv=k.qkv+G;b.z=k.qkv+G+C;b.alpha_beta=k.ab+G;b.a=k.a+G;b.dt=k.dt+G;b.norm_w=k.norm+G;b.conv_w=nullptr;
  b.state=take(k.in.state)+G;b.conv_state=take(k.in.history)+G;b.conv_scratch=take(k.in.conv)+G;
  b.qn=take(blank<float>(size_t(n)*KH*3+2*G))+G;b.kn=take(blank<float>(size_t(n)*VH*2+2*G))+G;
  b.raw=take(blank<float>(size_t(MaxN)*VH*D+2*G))+G;b.out=nullptr;b.out_q8=nullptr;
  auto*out=o.take<uint16_t>(size_t(MaxN)*VH*D+2*G);put(out,blank<uint16_t>(size_t(MaxN)*VH*D+2*G));b.out_half=out+G;
  b.qkv_stride=b.z_stride=Stride;b.eps=1e-6f;
 }
 return k;
}
static void call(Bank&k,unsigned mode,hipStream_t stream){
 bool ok=mode?lie_hip_qwen_gdn_fused_half(&k.b[mode],k.n,KH,VH,D,4,true,true,stream):lie_hip_qwen_gdn_window(&k.b[mode],k.n,KH,VH,D,4,true,true,4,stream);
 require(ok,"GDN API refused");hip(hipGetLastError());
}
static Host fetch(const Bank&k,unsigned m){const auto&b=k.b[m];return {get(b.state-G,State+2*G),get(b.conv_state-G,Hist+2*G),get(b.qn-G,size_t(k.n)*KH*3+2*G),get(b.kn-G,size_t(k.n)*VH*2+2*G),get(b.raw-G,size_t(MaxN)*VH*D+2*G),get(static_cast<uint16_t*>(b.out_half)-G,size_t(MaxN)*VH*D+2*G)};}
static void input_unchanged(const Bank&k){
 require(equal(get(k.qkv,k.in.qkv.size()),k.in.qkv)&&equal(get(k.ab,k.in.ab.size()),k.in.ab)&&equal(get(k.a,k.in.a.size()),k.in.a)&&equal(get(k.dt,k.in.dt.size()),k.in.dt)&&equal(get(k.norm,k.in.norm.size()),k.in.norm),"Immutable input modified");
 for(unsigned mode=0;mode<2;++mode){auto v=get(k.b[mode].conv_scratch-G,k.in.conv.size());guards(v,size_t(k.n)*C+Hist);
  require(!std::memcmp(v.data()+G,k.in.conv.data()+G,size_t(k.n)*C*4),"Convolved input modified");
  const auto*h=k.in.qkv.data()+G+size_t(k.n-3)*Stride;
  for(unsigned t=0;t<3;++t)require(!std::memcmp(v.data()+G+size_t(k.n)*C+t*C,h+t*Stride,C*4),"History scratch tail differs");
 }
}
static void validate(const Bank&k,const Host&a,const Host&b){
 exact("state",a.state,b.state);exact("history",a.history,b.history);exact("qn",a.qn,b.qn);exact("kn",a.kn,b.kn);exact("half",a.out,b.out);
 guards(a.state,State);guards(a.history,Hist);guards(a.qn,size_t(k.n)*KH*3);guards(a.kn,size_t(k.n)*VH*2);guards(a.out,size_t(k.n)*VH*D);guards(a.raw,size_t(k.n)*VH*D);
 require(equal(b.raw,blank<float>(b.raw.size())),"Candidate touched global raw buffer");
 for(size_t i=G;i<G+State;++i)require(std::isfinite(a.state[i]),"Nonfinite state");
 for(size_t i=G;i<G+size_t(k.n)*VH*D;++i){require(std::isfinite(a.raw[i]),"Unwritten/nonfinite raw");require((a.out[i]&0x7c00)!=0x7c00,"Unwritten/nonfinite half");}
 input_unchanged(k);
}
static void retain(gzFile f,unsigned id,const Bank&k,const Host&a,const Host&b,unsigned kind){
 uint64_t h[4]={id,k.n,kind,0};bytes(f,h,sizeof(h));
 for(auto*v:{&k.in.qkv,&k.in.conv,&k.in.ab,&k.in.a,&k.in.dt,&k.in.norm,&k.in.state,&k.in.history})single(f,*v);
 pair(f,a.state,b.state);pair(f,a.history,b.history);pair(f,a.qn,b.qn);pair(f,a.kn,b.kn);pair(f,a.out,b.out);pair(f,a.raw,b.raw);
}
static void capture(Owned&o,Bank&k,unsigned mode){hipGraph_t g=nullptr;hip(hipStreamBeginCapture(o.stream,hipStreamCaptureModeThreadLocal));call(k,mode,o.stream);hip(hipStreamEndCapture(o.stream,&g));o.graphs.push_back(g);hipGraphExec_t e=nullptr;hip(hipGraphInstantiate(&e,g,nullptr,nullptr,0));o.execs.push_back(e);k.exec[mode]=e;}
static void reset(Owned&o,Bank&k,unsigned m){auto&b=k.b[m];hip(hipMemcpyAsync(b.state-G,k.in.state.data(),k.in.state.size()*4,hipMemcpyHostToDevice,o.stream));hip(hipMemcpyAsync(b.conv_state-G,k.in.history.data(),k.in.history.size()*4,hipMemcpyHostToDevice,o.stream));hip(hipMemsetAsync(b.raw-G,255,(size_t(MaxN)*VH*D+2*G)*4,o.stream));hip(hipMemsetAsync(static_cast<uint16_t*>(b.out_half)-G,255,(size_t(MaxN)*VH*D+2*G)*2,o.stream));}
int main(int argc,char**argv){
 if(argc==2&&!std::strcmp(argv[1],"--build-info")){std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"gdn-full-head-half\",\"performance_assessed\":false}");return 0;}
 if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
 int fd=open(argv[2],O_CREAT|O_EXCL|O_WRONLY,0600);if(fd<0)return 2;gzFile f=gzdopen(fd,"wb1");if(!f){close(fd);return 2;}
 Owned o;unsigned cases=0,graphs=0,refusals=0,timed=0;bool complete=false;
 try{hipDeviceProp_t prop{};hip(hipGetDeviceProperties(&prop,0));require(!std::strncmp(prop.gcnArchName,"gfx1151",7)&&prop.warpSize==32,"Target mismatch");hip(hipStreamCreateWithFlags(&o.stream,hipStreamNonBlocking));bytes(f,"LIEGDNF1",8);
  unsigned salt=0;
  for(unsigned n:{16u,17u,31u,32u,33u,2047u,2048u,2049u}){
   auto k=make(o,n,salt++);call(k,0,o.stream);call(k,1,o.stream);hip(hipStreamSynchronize(o.stream));auto a=fetch(k,0),b=fetch(k,1);retain(f,cases,k,a,b,0);validate(k,a,b);++cases;
   std::printf("{\"case\":%u,\"rows\":%u,\"graph\":false,\"continuation\":false,\"exact\":true,\"raw_untouched\":true}\n",cases-1,n);std::fflush(stdout);
  }
  auto k=make(o,31,salt++);capture(o,k,0);capture(o,k,1);
  for(unsigned pass=0;pass<3;++pass){
   if(pass){auto fresh=generate(k.n,salt++);k.in.qkv=fresh.qkv;k.in.ab=fresh.ab;k.in.conv=fresh.conv;
    put(k.qkv,k.in.qkv);put(k.ab,k.in.ab);for(auto&v:k.b)put(v.conv_scratch-G,k.in.conv);
    // Bind initial state/history to this continuation's exact prior arrays.
    k.in.state=get(k.b[0].state-G,State+2*G);k.in.history=get(k.b[0].conv_state-G,Hist+2*G);
   }
   hip(hipGraphLaunch(k.exec[0],o.stream));hip(hipGraphLaunch(k.exec[1],o.stream));hip(hipStreamSynchronize(o.stream));auto a=fetch(k,0),b=fetch(k,1);retain(f,cases,k,a,b,0);validate(k,a,b);++cases;++graphs;
   std::printf("{\"case\":%u,\"rows\":31,\"graph\":true,\"continuation\":%s,\"exact\":true,\"raw_untouched\":true}\n",cases-1,pass?"true":"false");std::fflush(stdout);
  }
  auto refusal=[&](lie_qwen_gdn_bindings*b,unsigned n,unsigned kh,unsigned vh,unsigned d,unsigned taps,bool split,bool conv){require(!lie_hip_qwen_gdn_fused_half(b,n,kh,vh,d,taps,split,conv,o.stream),"Invalid binding admitted");++refusals;};
  auto good=k.b[1];auto before=fetch(k,1);
  refusal(nullptr,31,KH,VH,D,4,true,true);
  for(unsigned n:{0u,1u,8u,15u,8193u})refusal(&good,n,KH,VH,D,4,true,true);
  refusal(&good,31,1,VH,D,4,true,true);refusal(&good,31,KH,1,D,4,true,true);refusal(&good,31,KH,VH,64,4,true,true);refusal(&good,31,KH,VH,D,3,true,true);refusal(&good,31,KH,VH,D,4,false,true);refusal(&good,31,KH,VH,D,4,true,false);
  auto bad=good;bad.out_half=nullptr;refusal(&bad,31,KH,VH,D,4,true,true);bad=good;bad.out_q8=good.out_half;refusal(&bad,31,KH,VH,D,4,true,true);bad=good;bad.state_snapshots.rows[0]=good.state;refusal(&bad,31,KH,VH,D,4,true,true);bad=good;bad.conv_snapshots.rows[0]=good.conv_state;refusal(&bad,31,KH,VH,D,4,true,true);
  for(auto field:{&lie_qwen_gdn_bindings::qkv,&lie_qwen_gdn_bindings::z,&lie_qwen_gdn_bindings::alpha_beta,&lie_qwen_gdn_bindings::norm_w}){bad=good;bad.*field=nullptr;refusal(&bad,31,KH,VH,D,4,true,true);}
  bad=good;bad.conv_scratch=reinterpret_cast<float*>(reinterpret_cast<char*>(bad.conv_scratch)+4);refusal(&bad,31,KH,VH,D,4,true,true);bad=good;bad.state=reinterpret_cast<float*>(reinterpret_cast<char*>(bad.state)+4);refusal(&bad,31,KH,VH,D,4,true,true);bad=good;bad.out_half=reinterpret_cast<char*>(bad.out_half)+1;refusal(&bad,31,KH,VH,D,4,true,true);
  hip(hipStreamSynchronize(o.stream));auto after=fetch(k,1);require(equal(before.state,after.state)&&equal(before.out,after.out)&&equal(before.raw,after.raw)&&equal(before.history,after.history),"Refusal wrote output/state");
  std::array<Bank,3>banks;for(unsigned i=0;i<3;++i){banks[i]=make(o,2048,100+i);auto&v=banks[i];call(v,0,o.stream);call(v,1,o.stream);hip(hipStreamSynchronize(o.stream));auto a=fetch(v,0),b=fetch(v,1);retain(f,cases,v,a,b,1);validate(v,a,b);v.reference=std::move(a);capture(o,v,0);capture(o,v,1);++cases;}
  hipEvent_t begin=nullptr,end=nullptr;hip(hipEventCreate(&begin));hip(hipEventCreate(&end));o.events.push_back(begin);o.events.push_back(end);
  for(unsigned round=0;round<14;++round){float ms[2]{};
   for(unsigned order=0;order<2;++order){unsigned mode=(round+order)%2;for(auto&v:banks)reset(o,v,mode);
    hip(hipEventRecord(begin,o.stream));for(auto&v:banks)hip(hipGraphLaunch(v.exec[mode],o.stream));hip(hipEventRecord(end,o.stream));hip(hipEventSynchronize(end));hip(hipEventElapsedTime(&ms[mode],begin,end));
    for(auto&v:banks){auto got=fetch(v,mode);require(equal(got.state,v.reference.state)&&equal(got.history,v.reference.history)&&equal(got.out,v.reference.out),"Timed complete state/history/half differs");timed+=3;
     if(mode)require(equal(got.raw,blank<float>(got.raw.size())),"Timed candidate touched raw");}
   }
   std::printf("{\"timing_round\":%u,\"warmup\":%s,\"first\":%u,\"calls\":3,\"parent_ms\":%.9g,\"fused_ms\":%.9g,\"complete_reference_cases\":[11,12,13],\"full_arrays_compared_before_reuse\":true}\n",round,round<2?"true":"false",round%2,ms[0],ms[1]);std::fflush(stdout);
  }
  for(auto&v:banks)input_unchanged(v);complete=true;
 }catch(const std::exception&e){std::fprintf(stderr,"GDN fused half: %s\n",e.what());}
 bool retired=o.close(),closed=gzclose(f)==Z_OK;
 std::printf("{\"complete\":%s,\"cases\":%u,\"graph_replays\":%u,\"refusals\":%u,\"timed_complete_arrays\":%u,\"closed\":%s,\"archive_closed\":%s,\"performance_assessed\":true}\n",complete?"true":"false",cases,graphs,refusals,timed,retired?"true":"false",closed?"true":"false");
 return complete&&cases==14&&graphs==3&&refusals==23&&timed==252&&retired&&closed?0:1;
}
