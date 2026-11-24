// SPDX-License-Identifier: MIT
// Synthetic full-output qualification. No model inference or default selector.
#if defined(LIE_HMN_REGISTER_EVEN_FIXTURE)
#include "hc-moe-register-even-probe.h"
#define lie_qualify_hc_moe_next lie_qualify_hc_moe_register_even
#ifndef LIE_HMN_FIXTURE_OPERATOR
#define LIE_HMN_FIXTURE_OPERATOR "hc-moe-register-even"
#endif
#ifndef LIE_HMN_TIMING_FIELD
#define LIE_HMN_TIMING_FIELD "register_even"
#endif
#else
#include "hc-moe-next-probe.h"
#endif
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <zlib.h>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
static void require(bool b,const char *s){if(!b)throw std::runtime_error(s);}
static void hip(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
constexpr size_t G=16,H=2560,D=10240;
#if defined(LIE_HMN_REGISTER_EVEN_FIXTURE)
constexpr unsigned kGateStride=513;  // Actual original-model router width.
constexpr const char* kGateMetadata=",\"gate_stride\":513";
#else
constexpr unsigned kGateStride=257;
constexpr const char* kGateMetadata="";
#endif
static float value(size_t i,unsigned kind,unsigned seed){
 uint32_t x=uint32_t(i)^uint32_t(0x9e3779b9u*(kind+1))^uint32_t(seed*719u);
 x^=x>>16;x*=0x7feb352du;x^=x>>15;x*=0x846ca68bu;x^=x>>16;
 return float(int(x%1025)-512)/1024.f;
}
static uint64_t fingerprint(const void *p,size_t n){auto*x=static_cast<const unsigned char*>(p);uint64_t h=14695981039346656037ull;for(size_t i=0;i<n;++i){h^=x[i];h*=1099511628211ull;}return h;}
struct Device{
 std::vector<void*>owned;hipStream_t s{};hipEvent_t begin{},end{};
 Device(){hip(hipStreamCreateWithFlags(&s,hipStreamNonBlocking));hip(hipEventCreate(&begin));hip(hipEventCreate(&end));}
 void*take(size_t n){void*p=nullptr;hip(hipMalloc(&p,n));owned.push_back(p);return p;}
 void close(){hip(hipStreamSynchronize(s));while(!owned.empty()){hip(hipFree(owned.back()));owned.pop_back();}hip(hipEventDestroy(begin));begin=nullptr;hip(hipEventDestroy(end));end=nullptr;hip(hipStreamDestroy(s));s=nullptr;}
 ~Device(){if(s)(void)hipStreamSynchronize(s);for(auto*p:owned)(void)hipFree(p);if(begin)(void)hipEventDestroy(begin);if(end)(void)hipEventDestroy(end);if(s)(void)hipStreamDestroy(s);}
};
struct Buffer{
 size_t width,count;std::vector<unsigned char>host;void*device{};
 Buffer(Device&d,size_t w,size_t active):width(w),count(active),host((active+2*G)*w,0xa5),device(d.take(host.size())){}
 void*ptr(){return static_cast<unsigned char*>(device)+G*width;}
 size_t bytes()const{return count*width;}
 void upload(Device&d){hip(hipMemcpyAsync(device,host.data(),host.size(),hipMemcpyHostToDevice,d.s));}
 std::vector<unsigned char>read(Device&d){std::vector<unsigned char>v(host.size());hip(hipMemcpyAsync(v.data(),device,v.size(),hipMemcpyDeviceToHost,d.s));hip(hipStreamSynchronize(d.s));return v;}
 void set(size_t i,float x){if(width==4)std::memcpy(host.data()+(G+i)*4,&x,4);else{uint16_t h=std::bit_cast<uint16_t>(__float2half_rn(x));std::memcpy(host.data()+(G+i)*2,&h,2);}}
};
static void check_values(const Buffer&b,const std::vector<unsigned char>&v){
 for(size_t i=0;i<G*b.width;++i)require(v[i]==0xa5&&v[v.size()-1-i]==0xa5,"Output guard changed");
 for(size_t j=0;j<b.count;++j){if(b.width==4){float x;std::memcpy(&x,v.data()+(G+j)*4,4);require(std::isfinite(x),"Nonfinite float output");}else{uint16_t x;std::memcpy(&x,v.data()+(G+j)*2,2);require((x&0x7c00)!=0x7c00,"Nonfinite half output");}}
}
static uint64_t compare(gzFile f,unsigned test,unsigned n,unsigned slot,const Buffer&b,const std::vector<unsigned char>&a,const std::vector<unsigned char>&c,bool retain){
 require(a.size()==c.size(),"Output length mismatch");check_values(b,a);check_values(b,c);
 if(a!=c){size_t j=0;while(a[j]==c[j])++j;std::fprintf(stderr,"Mismatch case=%u rows=%u slot=%u element=%zu byte=%zu control=%u candidate=%u\n",test,n,slot,j/b.width,j,a[j],c[j]);}
 if(retain){uint64_t header[]={test,n,slot,b.width,b.count+2*G};require(gzwrite(f,header,sizeof(header))==sizeof(header),"Archive header");for(size_t j=0;j<a.size();j+=16384){unsigned z=unsigned(std::min(size_t(16384),a.size()-j));require(gzwrite(f,a.data()+j,z)==int(z)&&gzwrite(f,c.data()+j,z)==int(z),"Archive array");}}
 require(a==c,"Complete outputs differ");auto bad=c;bad[G*b.width+b.bytes()/2]^=1;require(a!=bad,"Negative bit control failed");return fingerprint(a.data(),a.size());
}
int main(int argc,char**argv){
#if defined(LIE_HMN_REGISTER_EVEN_FIXTURE)
 if(argc==2&&!std::strcmp(argv[1],"--build-info")){std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"" LIE_HMN_FIXTURE_OPERATOR "\",\"gate_stride\":513,\"performance_assessed\":false}");return 0;}
#else
 if(argc==2&&!std::strcmp(argv[1],"--build-info")){std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"hc-moe-next\",\"performance_assessed\":false}");return 0;}
#endif
 if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
 gzFile arrays=nullptr;
 try{
 hipDeviceProp_t prop{};hip(hipGetDeviceProperties(&prop,0));require(!std::strncmp(prop.gcnArchName,"gfx1151",7)&&prop.warpSize==32,"Target mismatch");
#ifdef LIE_HMN_STAGE_OPEN
 LIE_HMN_STAGE_OPEN(argv[2]);
#endif
 arrays=gzopen(argv[2],"wb1x");require(arrays,"Archive exists/unavailable");unsigned test=0;
 const unsigned sizes[]={16,17,95,96,127,128,2047,2048,2049};
 for(unsigned n:sizes){
  Device d;const unsigned used=test==0?1:test==1?32:10,seed=139+test*617;bool zero=test==2;
  Buffer expert(d,2,size_t(n)*used*H),weights(d,4,size_t(n)*used),shared(d,4,size_t(n)*H),gate(d,4,size_t(n)*kGateStride),gamma(d,4,D),next_w(d,4,4*D);
  auto fill_inputs=[&](unsigned input_seed,bool input_zero){
  for(size_t i=0;i<expert.count;++i)expert.set(i,input_zero?0:value(i,0,input_seed));
  for(size_t i=0;i<weights.count;++i)weights.set(i,value(i,1,input_seed)*.25f);
  for(size_t i=0;i<shared.count;++i)shared.set(i,input_zero?0:value(i,2,input_seed)*.25f);
  for(size_t i=0;i<gate.count;++i)gate.set(i,value(i,3,input_seed)*16);
  for(size_t i=0;i<gamma.count;++i)gamma.set(i,1+value(i,4,input_seed)*.5f);
  for(size_t i=0;i<next_w.count;++i)next_w.set(i,value(i,5,input_seed)*.0625f);
  };
  fill_inputs(seed,zero);
  for(auto*b:{&expert,&weights,&shared,&gate,&gamma,&next_w})b->upload(d);
  Buffer res0(d,4,size_t(n)*D),res1(d,4,size_t(n)*D),sc0(d,4,size_t(n)*4),sc1(d,4,size_t(n)*4),ha0(d,2,size_t(n)*D),ha1(d,2,size_t(n)*D),in0(d,4,size_t(n)*12),in1(d,4,size_t(n)*12);
  Buffer*outputs[2][4]={{&res0,&sc0,&ha0,&in0},{&res1,&sc1,&ha1,&in1}};
  auto fill_outputs=[&](unsigned input_seed,bool input_zero){
  for(size_t i=0;i<res0.count;++i){float x=input_zero?0:value(i,6,input_seed);res0.set(i,x);res1.set(i,x);}
  for(size_t i=0;i<in0.count;++i){float x=value(i,7,input_seed)*8;in0.set(i,x);in1.set(i,x);}
  };
  fill_outputs(seed,zero);
  lie_hmn_binding binding[2]{};
  for(unsigned v=0;v<2;++v){auto&b=binding[v];b.rows=n;b.hidden=H;b.streams=4;b.used=used;b.parts=3;b.gate_stride=kGateStride;
   Buffer*list[]={outputs[v][0],&expert,&weights,&shared,&gate,outputs[v][3],&gamma,outputs[v][1],outputs[v][2],&next_w,outputs[v][3]};
   for(unsigned i=0;i<LIE_HMN_BUFFERS;++i)b.buffer[i]={list[i]->ptr(),list[i]->bytes()};require(lie_hmn_plan(&b),"Binding refused");}
  auto reset=[&](unsigned v){for(auto*b:outputs[v])b->upload(d);};
  auto launch=[&](unsigned v){require(lie_qualify_hc_moe_next(&binding[v],v,d.s),"Launch refused");};
#ifdef LIE_HMN_STAGE_RESET
  LIE_HMN_STAGE_RESET(d.s);
#endif
  unsigned refused=0;
  if(test==0){for(unsigned v=0;v<2;++v){auto bad=binding[v];bad.rows=8193;require(!lie_qualify_hc_moe_next(&bad,v,d.s),"Over-limit launch accepted");++refused;bad=binding[v];bad.parts=2;require(!lie_qualify_hc_moe_next(&bad,v,d.s),"Wrong partials accepted");++refused;for(unsigned i=0;i<LIE_HMN_BUFFERS;++i){bad=binding[v];bad.buffer[i].data=nullptr;require(!lie_qualify_hc_moe_next(&bad,v,d.s),"Null launch accepted");++refused;}}
#if defined(LIE_HMN_FIXED_WIDTH_FIXTURE)
   for(unsigned v=0;v<2;++v)for(unsigned width:{0u,2559u,2561u,UINT32_MAX}){
    auto bad=binding[v];bad.hidden=width;
    require(!lie_qualify_hc_moe_next(&bad,v,d.s),"Wrong hidden width accepted");++refused;
   }
#endif
   std::printf("{\"invalid_bindings_refused\":%u}\n",refused);}
  reset(0);reset(1);uint64_t golden[2][4]{};
  for(unsigned pass=0;pass<2;++pass){launch(0);launch(1);for(unsigned slot=0;slot<4;++slot){auto a=outputs[0][slot]->read(d),b=outputs[1][slot]->read(d);golden[pass][slot]=compare(arrays,test,n,pass*4+slot,*outputs[0][slot],a,b,true);}
#ifdef LIE_HMN_STAGE_RETAIN
   LIE_HMN_STAGE_RETAIN(0,test*2+pass,n);
#endif
  }
  std::printf("{\"case\":%u,\"rows\":%u,\"used\":%u,\"seed\":%u,\"zero\":%s,\"continuations\":2,\"array_pairs\":8,\"exact\":true%s,\"golden\":[[%llu,%llu,%llu,%llu],[%llu,%llu,%llu,%llu]]}\n",test,n,used,seed,zero?"true":"false",kGateMetadata,(unsigned long long)golden[0][0],(unsigned long long)golden[0][1],(unsigned long long)golden[0][2],(unsigned long long)golden[0][3],(unsigned long long)golden[1][0],(unsigned long long)golden[1][1],(unsigned long long)golden[1][2],(unsigned long long)golden[1][3]);std::fflush(stdout);
  if(n==2048){
   hipGraph_t graph[2]{};hipGraphExec_t exec[2]{};
   for(unsigned v=0;v<2;++v){reset(v);hip(hipStreamSynchronize(d.s));hip(hipStreamBeginCapture(d.s,hipStreamCaptureModeGlobal));launch(v);hip(hipStreamEndCapture(d.s,&graph[v]));size_t nodes=0;hip(hipGraphGetNodes(graph[v],nullptr,&nodes));
#if defined(LIE_HMN_REGISTER_EVEN_FIXTURE)
    require(nodes==1,"Captured node count");
    hipGraphNode_t node{};hip(hipGraphGetNodes(graph[v],&node,&nodes));
    hipGraphNodeType type{};hip(hipGraphNodeGetType(node,&type));
    require(type==hipGraphNodeTypeKernel,"Captured node type");
    hipKernelNodeParams params{};hip(hipGraphKernelNodeGetParams(node,&params));
    require(params.func==lie_qualify_hc_moe_register_even_kernel(v),"Captured kernel binding");
    require(params.func!=lie_qualify_hc_moe_register_even_kernel(!v),"Variants share captured function");
#if defined(LIE_HMN_VALIDATE_GRAPH)
    LIE_HMN_VALIDATE_GRAPH(params,binding[v],v);
#endif
#else
    require(nodes==(v?1u:2u),"Captured node count");
#endif
    hip(hipGraphInstantiate(&exec[v],graph[v],nullptr,nullptr,0));std::printf("{\"graph_variant\":%u,\"kernel_nodes\":%zu}\n",v,nodes);}
#if defined(LIE_HMN_REGISTER_EVEN_FIXTURE)
   for(unsigned rep=0;rep<3;++rep){
    const unsigned graph_case=9+rep,graph_seed=139+graph_case*617;
    fill_inputs(graph_seed,false);fill_outputs(graph_seed,false);
    for(auto*b:{&expert,&weights,&shared,&gate,&gamma,&next_w})b->upload(d);
    reset(0);reset(1);
    for(unsigned pass=0;pass<2;++pass){
     for(unsigned v=0;v<2;++v)hip(hipGraphLaunch(exec[v],d.s));
     for(unsigned slot=0;slot<4;++slot){auto a=outputs[0][slot]->read(d),b=outputs[1][slot]->read(d);compare(arrays,graph_case,n,pass*4+slot,*outputs[0][slot],a,b,true);}
#ifdef LIE_HMN_STAGE_RETAIN
     LIE_HMN_STAGE_RETAIN(1,rep*2+pass,n);
#endif
    }
    for(auto*b:{&expert,&weights,&shared,&gate,&gamma,&next_w})require(b->read(d)==b->host,"Graph input modified");
    std::printf("{\"case\":%u,\"rows\":%u,\"used\":%u,\"seed\":%u,\"zero\":false,\"continuations\":2,\"array_pairs\":8,\"exact\":true,\"graph_fixture\":true,\"gate_stride\":%u}\n",graph_case,n,used,graph_seed,kGateStride);
    std::printf("{\"graph_replay\":%u,\"complete_arrays_exact\":true,\"changed_inputs\":true,\"continuations\":2}\n",rep);
   }
   fill_inputs(seed,zero);fill_outputs(seed,zero);
   for(auto*b:{&expert,&weights,&shared,&gate,&gamma,&next_w})b->upload(d);
#else
   for(unsigned rep=0;rep<3;++rep){for(unsigned v=0;v<2;++v){reset(v);hip(hipGraphLaunch(exec[v],d.s));}for(unsigned slot=0;slot<4;++slot){auto a=outputs[0][slot]->read(d),b=outputs[1][slot]->read(d);require(compare(arrays,test,n,slot,*outputs[0][slot],a,b,false)==golden[0][slot],"Graph output differs");}std::printf("{\"graph_replay\":%u,\"complete_arrays_exact\":true}\n",rep);}
#endif
   for(unsigned v=0;v<2;++v){hip(hipGraphExecDestroy(exec[v]));hip(hipGraphDestroy(graph[v]));}
   for(unsigned round=0;round<8;++round){for(unsigned order=0;order<2;++order){unsigned v=(round+order)&1;reset(v);hip(hipEventRecord(d.begin,d.s));for(unsigned rep=0;rep<2;++rep)launch(v);hip(hipEventRecord(d.end,d.s));hip(hipEventSynchronize(d.end));float ms;hip(hipEventElapsedTime(&ms,d.begin,d.end));
#if defined(LIE_HMN_REGISTER_EVEN_FIXTURE)
    std::printf("{\"timing_round\":%u,\"warmup\":%s,\"" LIE_HMN_TIMING_FIELD "\":%s,\"calls\":2,\"milliseconds\":%.9g}\n",round,round<2?"true":"false",v?"true":"false",double(ms));
#else
    std::printf("{\"timing_round\":%u,\"warmup\":%s,\"fused\":%s,\"calls\":2,\"milliseconds\":%.9g}\n",round,round<2?"true":"false",v?"true":"false",double(ms));
#endif
    }
    for(unsigned slot=0;slot<4;++slot){auto a=outputs[0][slot]->read(d),b=outputs[1][slot]->read(d);require(compare(arrays,test,n,slot,*outputs[0][slot],a,b,false)==golden[1][slot],"Timed output differs");}
#ifdef LIE_HMN_STAGE_RETAIN
    LIE_HMN_STAGE_RETAIN(2,round,n);
#endif
    std::printf("{\"timed_output_round\":%u,\"complete_arrays_exact\":true,\"matches_saved_continuation\":true}\n",round);std::fflush(stdout);}
  }
  // The input-only buffers, including padding, must remain unchanged.
  for(auto*b:{&expert,&weights,&shared,&gate,&gamma,&next_w})require(b->read(d)==b->host,"Input modified");
  d.close();
  ++test;
 }
 require(gzclose(arrays)==Z_OK,"Archive close");arrays=nullptr;
#ifdef LIE_HMN_STAGE_FINISH
 LIE_HMN_STAGE_FINISH();
#endif
#if defined(LIE_HMN_REGISTER_EVEN_FIXTURE)
 std::puts("{\"passed\":true,\"cases\":12,\"array_pairs\":96,\"negative_controls\":96,\"model_inference\":false}");return 0;
#else
 std::puts("{\"passed\":true,\"cases\":9,\"array_pairs\":72,\"negative_controls\":72,\"model_inference\":false}");return 0;
#endif
 }catch(const std::exception&e){if(arrays)gzclose(arrays);
#ifdef LIE_HMN_STAGE_ABORT
 LIE_HMN_STAGE_ABORT();
#endif
 std::fprintf(stderr,"HC MoE qualification failed: %s\n",e.what());return 1;}
}
