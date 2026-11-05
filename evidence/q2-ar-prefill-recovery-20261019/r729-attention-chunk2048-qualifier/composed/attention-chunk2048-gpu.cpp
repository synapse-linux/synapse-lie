// SPDX-License-Identifier: MIT
// Private synthetic component qualifier; no host model forward or model speed.
#define LIE_ATTN_QK_TAGGED_FIXTURE 1
#include "attention-chunk2048.h"
#include "attention-query-group.h"
#if defined(LIE_ATTN_QK_TAGGED_FIXTURE)
#include "attention-qk-tagged.h"
#include "lie/hip_qwen_attention.h"
#elif defined(LIE_ATTN_QK_PRUNE_FIXTURE)
#include "attention-qk-prune.h"
#include "lie/hip_qwen_attention.h"
#elif defined(LIE_ATTN_WAVE_STAGING_FIXTURE)
#include "attention-wave-staging.h"
#include "lie/hip_qwen_attention.h"
#endif
#include "capture-loaded-hip-code.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
static_assert(std::endian::native == std::endian::little);
constexpr size_t Width=24*256, KvWidth=2*256, Guard=128;
constexpr float Poison=-12345;
#if defined(LIE_ATTN_WAVE_STAGING_FIXTURE) || defined(LIE_ATTN_QK_PRUNE_FIXTURE) || defined(LIE_ATTN_QK_TAGGED_FIXTURE)
constexpr bool WaveStaging=true;
constexpr const char* ArmField="arm";
constexpr double PairAbs=0, PairRel=0, OracleAbs=1e-3, OracleRel=1e-3;
#else
constexpr bool WaveStaging=false;
constexpr const char* ArmField="width";
constexpr double PairAbs=5e-4, PairRel=5e-4, OracleAbs=1e-3, OracleRel=1e-3;
#endif
#if defined(LIE_ATTN_QK_TAGGED_FIXTURE)
constexpr const char *CandidateStem="WmmaTaggedChunk2048Kernel";
#elif defined(LIE_ATTN_QK_PRUNE_FIXTURE)
constexpr const char *CandidateStem="WmmaQkPrunedAttentionKernel";
#else
constexpr const char *CandidateStem="WmmaWaveOwnedKAttentionKernel";
#endif
// The original archive's role4/role1 identifiers are retained. In wave-staging
// mode both roles have four actual query rows per CTA; logs name the field arm.
unsigned query_rows(unsigned arm){return WaveStaging?4:arm;}
void require(bool ok,const char*why){if(!ok)throw std::runtime_error(why);}
void check(hipError_t rc){require(rc==hipSuccess,hipGetErrorString(rc));}
void retire(hipError_t rc,bool&ok)noexcept{if(rc!=hipSuccess){ok=false;std::fprintf(stderr,"Resource closure: %s\n",hipGetErrorString(rc));}}
struct Stream{hipStream_t x{};bool&ok;explicit Stream(bool&s):ok(s){check(hipStreamCreateWithFlags(&x,hipStreamNonBlocking));}
 ~Stream(){if(x){retire(hipStreamSynchronize(x),ok);retire(hipStreamDestroy(x),ok);}}};
struct Graph{hipGraph_t g{};hipGraphExec_t e{};bool&ok;explicit Graph(bool&s):ok(s){}
 ~Graph(){if(e)retire(hipGraphExecDestroy(e),ok);if(g)retire(hipGraphDestroy(g),ok);}};
struct Events{hipEvent_t a{},b{};bool&ok;explicit Events(bool&s):ok(s){check(hipEventCreate(&a));check(hipEventCreate(&b));}
 ~Events(){if(a)retire(hipEventDestroy(a),ok);if(b)retire(hipEventDestroy(b),ok);}};
template<class T>struct Device{
 unsigned char*base{};T*p{};size_t count;bool&ok;
 Device(size_t n,bool&s):count(n),ok(s){check(hipMalloc(&base,n*sizeof(T)+2*Guard));p=reinterpret_cast<T*>(base+Guard);check(hipMemset(base,0xa5,n*sizeof(T)+2*Guard));}
 ~Device(){if(base)retire(hipFree(base),ok);}Device(const Device&)=delete;
 void put(const std::vector<T>&v){require(v.size()==count,"Upload size differs");check(hipMemcpy(p,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));}
 std::vector<T>get()const{std::vector<T>v(count);check(hipMemcpy(v.data(),p,count*sizeof(T),hipMemcpyDeviceToHost));return v;}
 std::array<unsigned char,2*Guard>guards()const{std::array<unsigned char,2*Guard>v{};check(hipMemcpy(v.data(),base,Guard,hipMemcpyDeviceToHost));check(hipMemcpy(v.data()+Guard,base+Guard+count*sizeof(T),Guard,hipMemcpyDeviceToHost));return v;}
 void unchanged(const std::vector<T>&v)const{
  require(v.size()==count,"Read-only span differs");std::vector<T>part(std::min(count,size_t(1<<20)));
  for(size_t i=0;i<count;i+=part.size()){size_t n=std::min(part.size(),count-i);check(hipMemcpy(part.data(),p+i,n*sizeof(T),hipMemcpyDeviceToHost));require(!std::memcmp(part.data(),v.data()+i,n*sizeof(T)),"Read-only tensor changed");}
  auto g=guards();require(std::all_of(g.begin(),g.end(),[](auto x){return x==0xa5;}),"Input guard changed");
 }
};
struct Spec{uint32_t i,n,start,pattern,selected,seed;bool gate,graph,timed;};
std::vector<Spec>specs(){
 std::vector<Spec>v;auto add=[&](uint32_t n,uint32_t start,uint32_t pattern,uint32_t selected,bool gate=true,bool graph=false,bool timed=false){auto i=uint32_t(v.size());v.push_back({i,n,start,pattern,selected,0x9e3779b9u^i,gate,graph,timed});};
 add(1,0,0,0,false);add(4,0,0,0);add(7,125,2,13);add(5,65529,2,512);
 add(3,65536,2,512);add(5,131067,2,512);add(1,262143,2,513);
 add(1,262143,2,514);add(3,16384,1,0);add(3,32768,3,17);
 add(17,508,2,13);add(3,0,1,0,false);
 for(unsigned i=0;i<3;++i)add(7,131065,2,512,true,true);
 for(uint32_t depth:{8192u,32768u,131072u,262144u}){
  add(2048,depth-2048,4,512,true,false,true); // frozen real model mask
  add(2048,depth-2048,5,512,true,false,true); // all query masks identical
 }
 for(uint32_t start:{6144u,129024u})
  for(unsigned change=0;change<3;++change)add(2048,start,2,512,true,true);
 require(v.size()==29,"Case inventory differs");return v;
}
uint32_t mix(uint32_t x){x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;return x^(x>>16);}
float value(uint32_t index,uint32_t seed,uint32_t salt,float amplitude=1){return float(int(mix(index^seed^salt)&1023)-512)*(amplitude/512);}
std::vector<float>floats(size_t n,uint32_t seed,uint32_t salt,float amplitude){std::vector<float>v(n);for(size_t i=0;i<n;++i)v[i]=value(uint32_t(i),seed,salt,amplitude);return v;}
std::vector<__half>halves(size_t n,uint32_t seed,uint32_t salt,bool zero=false){std::vector<__half>v(n);for(size_t i=0;i<n;++i)v[i]=__float2half(zero?0:value(uint32_t(i),seed,salt));return v;}
std::vector<uint32_t>mask(Spec s,const std::filesystem::path&root){
 std::vector<uint32_t>v(size_t(s.n)*2050,0xffffffffu);
 if(s.pattern==4){auto p=root/("mask-"+std::to_string(s.start+s.n)+".bin");require(std::filesystem::is_regular_file(p)&&std::filesystem::file_size(p)==v.size()*4,"Real mask size differs");std::ifstream f(p,std::ios::binary);f.read(reinterpret_cast<char*>(v.data()),std::streamsize(v.size()*4));require(bool(f)&&f.peek()==EOF,"Real mask read failed");return v;}
 for(uint32_t r=0;r<s.n;++r){auto*p=v.data()+size_t(r)*2050;uint32_t complete=(s.start+r+1)/4,words=(s.start+s.n+127)/128;std::fill(p,p+words,0);
  if(s.pattern==1){std::fill(p,p+words,0xffffffffu);continue;}
  if(s.pattern==0)continue;
  uint32_t available=s.pattern==5?s.start/4:complete,selected=std::min(s.selected,available);
  // Fixed-stride permutation without duplicate picks; variation across rows
  // gives independent masks. Identical-mask cases intentionally omit row salt.
  uint32_t base=available?mix(s.seed^(s.pattern==5?0:r))%available:0;
  for(uint32_t j=0;j<selected;++j){uint32_t b=(base+j)%available;p[b/32]|=1u<<(b%32);}
 }
 return v;
}
std::vector<uint32_t>visible(Spec s,uint32_t r,const std::vector<uint32_t>&m){
 std::vector<uint32_t>keys;const uint32_t pos=s.start+r,complete=(pos+1)/4;
 for(uint32_t k=0;k<=pos;++k)if(k/4>=complete||((m[size_t(r)*2050+(k/4)/32]>>((k/4)%32))&1u))keys.push_back(k);
 return keys;
}
std::vector<uint32_t>oracle_rows(Spec s){
 if(!s.timed&&s.n!=2048){std::vector<uint32_t>v(s.n);std::iota(v.begin(),v.end(),0);return v;}
 return {0,s.n/2,s.n-1};
}
std::vector<double>oracle(Spec s,const std::vector<float>&q,const std::vector<float>&g,
 const std::vector<__half>&k,const std::vector<__half>&v,const std::vector<uint32_t>&m,
 const std::vector<uint32_t>&rows){
 std::vector<double>out(size_t(rows.size())*Width,0);
 for(size_t ri=0;ri<rows.size();++ri){uint32_t r=rows[ri];auto keys=visible(s,r,m);if(keys.empty())continue;
  for(unsigned h=0;h<24;++h){std::vector<double>scores(keys.size());double maximum=-INFINITY;
   for(size_t t=0;t<keys.size();++t){double dot=0;size_t off=size_t(keys[t])*KvWidth+(h/12)*256;
    for(unsigned d=0;d<256;++d)dot+=double(q[size_t(r)*Width+h*256+d])*__half2float(k[off+d]);
    scores[t]=dot/16;maximum=std::max(maximum,scores[t]);}
   double denominator=0;for(double&x:scores){x=std::exp(x-maximum);denominator+=x;}
   auto*target=out.data()+ri*Width+h*256;
   for(size_t t=0;t<keys.size();++t){double p=scores[t]/denominator;size_t off=size_t(keys[t])*KvWidth+(h/12)*256;
    for(unsigned d=0;d<256;++d)target[d]+=p*__half2float(v[off+d]);}
   if(s.gate)for(unsigned d=0;d<256;++d)target[d]/=1+std::exp(-double(g[size_t(r)*Width+h*256+d]));
  }
 }
 return out;
}
void raw(std::ofstream&f,const void*p,size_t n){f.write(static_cast<const char*>(p),std::streamsize(n));require(bool(f),"Array archive write failed");}
template<class T>void raw(std::ofstream&f,const std::vector<T>&v){raw(f,v.data(),v.size()*sizeof(T));}
lie_diag_attention_query_group_view view(Spec s,const Device<float>&q,const Device<float>&g,
 const Device<__half>&k,const Device<__half>&v,const Device<uint32_t>&m,const Device<float>&out,bool last=false){
 return {q.p,s.gate?g.p:nullptr,k.p,v.p,m.p,out.p,q.count*4,s.gate?g.count*4:0,
  k.count*2,v.count*2,m.count*4,out.count*4,s.n,s.start,2050,last};
}
int submit_entry(const lie_diag_attention_query_group_view&v,unsigned width,hipStream_t stream){
#if defined(LIE_ATTN_QK_TAGGED_FIXTURE)
 if(width==1)return lie_diag_attention_chunk2048_submit(&v,stream);
#endif
#if defined(LIE_ATTN_QK_PRUNE_FIXTURE)
 if(width==1)return lie_diag_attention_qk_prune_submit(&v,stream);
#endif
#if defined(LIE_ATTN_WAVE_STAGING_FIXTURE)
 if(width==1)return lie_diag_attention_wave_staging_submit(&v,stream);
#endif
#if defined(LIE_ATTN_WAVE_STAGING_FIXTURE) || defined(LIE_ATTN_QK_PRUNE_FIXTURE) || defined(LIE_ATTN_QK_TAGGED_FIXTURE)
 lie_diag_attention_query_group_plan plan{};
 if(width!=4||!lie_diag_attention_query_group_plan_make(&v,4,&plan))return -1;
 return lie_diag_attention_qk_tagged_submit(&v,stream);
#else
 return lie_diag_attention_query_group_submit(&v,width,stream);
#endif
}
void enqueue(const lie_diag_attention_query_group_view&v,unsigned width,hipStream_t stream){
 require(submit_entry(v,width,stream)==0,"Private entry refused");check(hipGetLastError());}
void graph_check(Graph&g,const lie_diag_attention_query_group_view&v,unsigned width,hipStream_t stream){
 size_t n=0,edges=0;check(hipGraphGetNodes(g.g,nullptr,&n));require(n==1,"Graph kernel count differs");
 hipGraphNode_t node{};check(hipGraphGetNodes(g.g,&node,&n));hipGraphNodeType type{};check(hipGraphNodeGetType(node,&type));require(type==hipGraphNodeTypeKernel,"Graph node type differs");
 hipKernelNodeParams p{};check(hipGraphKernelNodeGetParams(node,&p));const char*symbol=hipKernelNameRefByPtr(p.func,stream);
 const std::string stem=width==1&&v.rows==2048&&!v.last_only?CandidateStem:"WmmaQkTaggedAttentionKernel";
 const std::string expected="_ZN3lie8qwen_hip9attention"+std::to_string(stem.size())+stem+"ILj"+std::to_string(query_rows(width))+"ELj16ELb1ELb"+(v.start_pos>=65536?"1":"0")+"ELj2048EEEvPKfS4_PK6__halfS7_PKjjPfjjj";
 require(symbol&&symbol==expected,"Graph function differs");lie_diag_attention_query_group_plan plan{};require(lie_diag_attention_query_group_plan_make(&v,query_rows(width),&plan),"Graph plan refused");
 require(p.gridDim.x==plan.native.launch.x&&p.gridDim.y==2&&p.gridDim.z==1&&p.blockDim.x==256&&p.blockDim.y==1&&p.blockDim.z==1&&p.sharedMemBytes==0&&p.kernelParams,"Graph dimensions differ");
 std::array<uintptr_t,6>ptr{};for(unsigned i=0;i<5;++i)std::memcpy(&ptr[i],p.kernelParams[i],sizeof(uintptr_t));std::memcpy(&ptr[5],p.kernelParams[6],sizeof(uintptr_t));
 require(ptr==std::array<uintptr_t,6>{uintptr_t(v.q),uintptr_t(v.gate),uintptr_t(v.k),uintptr_t(v.v),uintptr_t(v.mask),uintptr_t(v.out)},"Graph pointers differ");
 std::array<uint32_t,4>u{};std::memcpy(&u[0],p.kernelParams[5],4);for(unsigned i=1;i<4;++i)std::memcpy(&u[i],p.kernelParams[6+i],4);
 require(u==std::array<uint32_t,4>{v.mask_words,v.start_pos,v.rows,plan.native.first_query_group},"Graph scalar arguments differ");
 check(hipGraphGetEdges(g.g,nullptr,nullptr,&edges));require(edges==0,"Graph edges differ");
 std::printf("{\"event\":\"graph\",\"%s\":%u,\"symbol\":\"%s\",\"nodes\":1,\"edges\":0,\"grid\":[%u,2,1],\"block\":[256,1,1],\"arguments_exact\":true}\n",ArmField,width,symbol,p.gridDim.x);
}
bool finite_pair(const std::vector<float>&a,const std::vector<float>&b,double&worst){
 bool good=a.size()==b.size();if(WaveStaging&&good)good=!std::memcmp(a.data(),b.data(),a.size()*sizeof(float));for(size_t i=0;i<a.size()&&good;++i){double delta=std::abs(double(a[i])-b[i]);worst=std::max(worst,delta);good=std::isfinite(a[i])&&std::isfinite(b[i])&&a[i]!=Poison&&b[i]!=Poison&&delta<=PairAbs+PairRel*std::abs(double(a[i]));}return good;
}
void archive_record(std::ofstream&file,Spec s,const std::vector<uint32_t>&m,
 const std::vector<uint32_t>&after,const std::vector<float>&parent,const std::vector<float>&candidate,
 const std::vector<float>&pl,const std::vector<float>&cl,const std::vector<uint32_t>&rows,
 const std::vector<double>&exact,const std::array<unsigned char,2*Guard>&gp,
 const std::array<unsigned char,2*Guard>&gc){
 const size_t count=parent.size(),begin=size_t((s.n-1)/4*4)*Width;
 const std::array<uint32_t,16>head={s.i,s.n,s.start,2050,s.pattern,s.selected,s.seed,uint32_t(s.gate),uint32_t(s.graph),uint32_t(s.timed),uint32_t(rows.size()),uint32_t(begin/Width),uint32_t(count),s.n,(s.n+3)/4,0};
 raw(file,head.data(),sizeof(head));raw(file,m);raw(file,after);raw(file,parent);raw(file,candidate);
 raw(file,pl.data()+begin,(count-begin)*4);raw(file,cl.data()+begin,(count-begin)*4);raw(file,rows);raw(file,exact);raw(file,gp.data(),gp.size());raw(file,gc.data(),gc.size());file.flush();require(bool(file),"Array archive flush failed");
}
int cpu_oracle_test(const std::filesystem::path&root){
 require(std::filesystem::is_directory(root)&&!std::filesystem::exists(root/"arrays.bin"),"CPU fixture directory differs");
 std::ofstream file(root/"arrays.bin",std::ios::binary);require(bool(file),"CPU archive open");raw(file,"LIEAQG1\0",8);uint32_t n=5;raw(file,&n,4);
 auto all=specs();all.resize(3);all.push_back({3,3,508,1,0,0x9e3779b9u^3,true,false,false});all.push_back({4,3,12,3,2,0x9e3779b9u^4,true,false,false});
 std::array<unsigned char,2*Guard>guard{};guard.fill(0xa5);
 for(auto s:all){size_t count=size_t(s.n)*Width,kv_count=size_t(s.start+s.n)*KvWidth;
  auto q=floats(count,s.seed,0x11111111,4),g=floats(count,s.seed,0x22222222,4);
  auto k=halves(kv_count,s.seed,0x33333333),v=halves(kv_count,s.seed,0x44444444,s.pattern==3);auto m=mask(s,root);auto rows=oracle_rows(s);auto truth=oracle(s,q,g,k,v,m,rows);std::vector<float>out(truth.begin(),truth.end());
  archive_record(file,s,m,m,out,out,out,out,rows,truth,guard,guard);
 }
 raw(file,"END1",4);raw(file,&n,4);file.close();require(bool(file),"CPU archive close");
 std::puts("{\"CPU_oracle_self_test\":true,\"records\":5,\"GPU_used\":false,\"model_inference\":false,\"performance_assessed\":false}");return 0;
}
void run_group(std::ofstream&file,const std::filesystem::path&root,const std::vector<Spec>&all,Stream&stream,bool&cleanup,unsigned&records){
 const auto first=all.front();size_t count=size_t(first.n)*Width,kv_count=size_t(first.start+first.n)*KvWidth;
 Device<float>dq(count,cleanup),dg(count,cleanup),dp(count,cleanup),dc(count,cleanup);
 Device<__half>dk(kv_count,cleanup),dv(kv_count,cleanup);Device<uint32_t>dm(size_t(first.n)*2050,cleanup);
 Graph pg(cleanup),cg(cleanup);Events events(cleanup);const std::vector<float>blank(count,Poison);
 auto pv=view(first,dq,dg,dk,dv,dm,dp),cv=view(first,dq,dg,dk,dv,dm,dc);
 if(first.graph)for(auto pair:{std::pair{&pg,4u},std::pair{&cg,1u}}){auto v=pair.second==4?pv:cv;check(hipStreamBeginCapture(stream.x,hipStreamCaptureModeThreadLocal));enqueue(v,pair.second,stream.x);check(hipStreamEndCapture(stream.x,&pair.first->g));graph_check(*pair.first,v,pair.second,stream.x);check(hipGraphInstantiate(&pair.first->e,pair.first->g,nullptr,nullptr,0));}
 for(auto s:all){
  auto q=floats(count,s.seed,0x11111111,4),g=floats(count,s.seed,0x22222222,4);
  auto k=halves(kv_count,s.seed,0x33333333),v=halves(kv_count,s.seed,0x44444444,s.pattern==3);auto m=mask(s,root);
  dq.put(q);dg.put(g);dk.put(k);dv.put(v);dm.put(m);dp.put(blank);dc.put(blank);
  pv=view(s,dq,dg,dk,dv,dm,dp);cv=view(s,dq,dg,dk,dv,dm,dc);
  auto submit=[&](unsigned width,bool last=false){auto a=width==4?pv:cv;a.last_only=last;if(s.graph&&!last)check(hipGraphLaunch(width==4?pg.e:cg.e,stream.x));else enqueue(a,width,stream.x);};
  submit(4);submit(1);check(hipStreamSynchronize(stream.x));auto parent=dp.get(),candidate=dc.get();
  auto rows=oracle_rows(s);auto exact=oracle(s,q,g,k,v,m,rows);double pair_error=0,pe=0,ce=0;bool numeric=finite_pair(parent,candidate,pair_error);
  for(size_t t=0;t<rows.size();++t)for(size_t d=0;d<Width;++d){size_t i=size_t(rows[t])*Width+d;double truth=exact[t*Width+d],a=std::abs(double(parent[i])-truth),b=std::abs(double(candidate[i])-truth);pe=std::max(pe,a);ce=std::max(ce,b);numeric&=std::isfinite(truth)&&a<=OracleAbs+OracleRel*std::abs(truth)&&b<=OracleAbs+OracleRel*std::abs(truth);}
  submit(4);submit(1);check(hipStreamSynchronize(stream.x));auto pr=dp.get(),cr=dc.get();require(!std::memcmp(pr.data(),parent.data(),count*4)&&!std::memcmp(cr.data(),candidate.data(),count*4),"Deterministic replay differs");
  dp.put(blank);dc.put(blank);submit(4,true);submit(1,true);check(hipStreamSynchronize(stream.x));auto pl=dp.get(),cl=dc.get();size_t begin=size_t((s.n-1)/4*4)*Width;
  for(size_t i=0;i<count;++i)require(i<begin?(pl[i]==Poison&&cl[i]==Poison):(pl[i]==parent[i]&&cl[i]==candidate[i]),"Final-group ownership or results differ");
  // Malformed descriptors must reject before any launch, in both arms.
  for(unsigned width:{4u,1u})for(unsigned fault=0;fault<4;++fault){auto bad=width==4?pv:cv;if(fault==0)bad.rows=0;if(fault==1)bad.out_bytes=1;if(fault==2)bad.start_pos=UINT32_MAX;if(fault==3)bad.mask_words=0;
   require(submit_entry(bad,width,stream.x)!=0,"Malformed launch accepted");
  }
  check(hipStreamSynchronize(stream.x));pr=dp.get();cr=dc.get();require(!std::memcmp(pr.data(),pl.data(),count*4)&&!std::memcmp(cr.data(),cl.data(),count*4),"Rejected launch touched output");
  dq.unchanged(q);dg.unchanged(g);dk.unchanged(k);dv.unchanged(v);dm.unchanged(m);auto after=dm.get();auto gp=dp.guards(),gc=dc.guards();
  archive_record(file,s,m,after,parent,candidate,pl,cl,rows,exact,gp,gc);
  require(std::all_of(gp.begin(),gp.end(),[](auto x){return x==0xa5;})&&std::all_of(gc.begin(),gc.end(),[](auto x){return x==0xa5;}),"Output guard changed");
  std::printf("{\"event\":\"numeric\",\"index\":%u,\"rows\":%u,\"start\":%u,\"pair_max_abs\":%.17g,\"parent_FP64_max_abs\":%.17g,\"candidate_FP64_max_abs\":%.17g,\"FP64_rows\":%zu,\"passed\":%s,\"immutable\":true,\"guards\":true,\"replay\":true,\"last_group\":true,\"refusals\":8}\n",s.i,s.n,s.start,pair_error,pe,ce,rows.size(),numeric?"true":"false");
  require(numeric,"Declared full-output/FP64 numerical bound failed");
  if(s.timed){
   // Complete kernel includes compaction/K/V/output. Transfers/oracles are out
   // of the operator scope; they cannot support a model throughput claim.
   dp.put(blank);dc.put(blank);for(unsigned repeat=0;repeat<12;++repeat){unsigned width=repeat<4?(repeat%2?1:4):(((repeat-4)%4==0||(repeat-4)%4==3)?4:1);
    check(hipStreamSynchronize(stream.x));auto start=std::chrono::steady_clock::now();check(hipEventRecord(events.a,stream.x));submit(width);check(hipEventRecord(events.b,stream.x));check(hipEventSynchronize(events.b));float ms=0;check(hipEventElapsedTime(&ms,events.a,events.b));double wall=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();require(std::isfinite(ms)&&ms>0&&std::isfinite(wall)&&wall>0,"Invalid operator timing");
    std::printf("{\"event\":\"timing\",\"index\":%u,\"sample\":%u,\"%s\":%u,\"warmup\":%s,\"hip_ms\":%.9g,\"wall_ms\":%.9g}\n",s.i,repeat,ArmField,width,repeat<4?"true":"false",ms,wall);
   }
   pr=dp.get();cr=dc.get();require(!std::memcmp(pr.data(),parent.data(),count*4)&&!std::memcmp(cr.data(),candidate.data(),count*4),"Timed complete output differs");
   dq.unchanged(q);dg.unchanged(g);dk.unchanged(k);dv.unchanged(v);dm.unchanged(m);
   gp=dp.guards();gc=dc.guards();require(std::all_of(gp.begin(),gp.end(),[](auto x){return x==0xa5;})&&std::all_of(gc.begin(),gc.end(),[](auto x){return x==0xa5;}),"Timed output guard changed");
  }
  ++records;
 }
}
}
int main(int argc,char**argv){
 std::setvbuf(stdout,nullptr,_IONBF,0);
 if(argc==3&&!std::strcmp(argv[1],"--cpu-oracle-self-test"))try{return cpu_oracle_test(argv[2]);}catch(const std::exception&e){std::fprintf(stderr,"CPU oracle self-test: %s\n",e.what());return 1;}
 if(argc==2&&!std::strcmp(argv[1],"--build-info")){
#if defined(LIE_ATTN_QK_TAGGED_FIXTURE)
  std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"attention-tagged-chunk2048\",\"records\":29,\"graph_replays\":9,\"timed_cases\":8,\"timing_samples_per_case\":12,\"exactness_class\":\"exact-to-parent\",\"parent_queries_per_CTA\":4,\"candidate_queries_per_CTA\":4,\"pair_abs\":0,\"pair_rel\":0,\"FP64_abs\":0.001,\"FP64_rel\":0.001,\"model_performance_assessed\":false}");
#elif defined(LIE_ATTN_QK_PRUNE_FIXTURE)
  std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"attention-qk-masked-tile-prune\",\"records\":23,\"graph_replays\":3,\"timed_cases\":8,\"timing_samples_per_case\":12,\"exactness_class\":\"exact-to-parent\",\"parent_queries_per_CTA\":4,\"candidate_queries_per_CTA\":4,\"pair_abs\":0,\"pair_rel\":0,\"FP64_abs\":0.001,\"FP64_rel\":0.001,\"model_performance_assessed\":false}");
#elif defined(LIE_ATTN_WAVE_STAGING_FIXTURE)
  std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"attention-wave-owned-k\",\"records\":23,\"graph_replays\":3,\"timed_cases\":8,\"timing_samples_per_case\":12,\"exactness_class\":\"exact-to-parent\",\"parent_queries_per_CTA\":4,\"candidate_queries_per_CTA\":4,\"pair_abs\":0,\"pair_rel\":0,\"FP64_abs\":0.001,\"FP64_rel\":0.001,\"model_performance_assessed\":false}");
#else
  std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"attention-single-query\",\"records\":23,\"graph_replays\":3,\"timed_cases\":8,\"timing_samples_per_case\":12,\"pair_abs\":0.0005,\"pair_rel\":0.0005,\"FP64_abs\":0.001,\"FP64_rel\":0.001,\"model_performance_assessed\":false}");
#endif
  return 0;}
 if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;std::filesystem::path root=argv[2];auto path=root/"arrays.bin";if(!std::filesystem::is_directory(root)||std::filesystem::exists(path))return 2;
 std::ofstream file(path,std::ios::binary);if(!file)return 2;bool cleanup=true,complete=false,captured=false,started=false;unsigned records=0;
 try{hipDeviceProp_t dev{};check(hipGetDeviceProperties(&dev,0));require(!std::strncmp(dev.gcnArchName,"gfx1151",7)&&(dev.gcnArchName[7]=='\0'||dev.gcnArchName[7]==':')&&dev.warpSize==32,"Unexpected GPU");started=true;
  Stream stream(cleanup);raw(file,"LIEAQG1\0",8);uint32_t n=29;raw(file,&n,4);auto all=specs();for(unsigned i=0;i<all.size();++i){if(i==12||i==23||i==26){run_group(file,root,{all[i],all[i+1],all[i+2]},stream,cleanup,records);i+=2;}else run_group(file,root,{all[i]},stream,cleanup,records);}
  raw(file,"END1",4);raw(file,&n,4);check(hipStreamSynchronize(stream.x));lie::qualify::capture_loaded_images(root,lie::qualify::LoadedImageScope::native_and_candidate);captured=true;complete=true;
 }catch(const std::exception&e){std::fprintf(stderr,"Attention query-group qualification: %s\n",e.what());}
 if(started&&!captured)try{lie::qualify::capture_loaded_images(root,lie::qualify::LoadedImageScope::native_and_candidate);captured=true;}catch(const std::exception&e){std::fprintf(stderr,"Image capture: %s\n",e.what());}
 file.close();bool closed=bool(file);std::printf("{\"event\":\"final\",\"complete\":%s,\"records\":%u,\"cleanup\":%s,\"archive_closed\":%s,\"loaded_images\":%s,\"model_inference\":false,\"model_performance_assessed\":false}\n",complete?"true":"false",records,cleanup?"true":"false",closed?"true":"false",captured?"true":"false");return complete&&records==29&&cleanup&&closed&&captured?0:1;
}
