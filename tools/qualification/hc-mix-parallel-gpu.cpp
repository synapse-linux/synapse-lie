// SPDX-License-Identifier: MIT
// Fixed HC up/mix operands; synthetic numerical qualification only.
#include "hc-mix-parallel-probe.h"
#include <hip/hip_runtime_api.h>
#include <zlib.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <memory>
#include <stdexcept>
#include <unistd.h>
#include <vector>
static void need(bool b,const char* s){if(!b)throw std::runtime_error(s);}
static void hip(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
constexpr size_t G=16,H=2560,D=10240,K=320;
#if defined(LIE_HMP_STEADY_TIMING) && LIE_HMP_STEADY_TIMING
constexpr unsigned WarmGraphs=8,TimedGraphs=32;
#else
constexpr unsigned WarmGraphs=0,TimedGraphs=4;
#endif
static uint32_t rng(uint32_t&x){x^=x<<13;x^=x>>17;x^=x<<5;return x;}
struct Device {
  std::vector<void*> buffers; hipStream_t stream{};
  std::vector<hipGraph_t> graphs; std::vector<hipGraphExec_t> execs;
  std::vector<hipEvent_t> events;
  ~Device(){if(stream||!buffers.empty())(void)close();}
  template<class T>T* take(size_t n){void*p;hip(hipMalloc(&p,n*sizeof(T)));buffers.push_back(p);return static_cast<T*>(p);}
  bool close(){bool ok=hipDeviceSynchronize()==hipSuccess;
    for(auto e:events)if(hipEventDestroy(e)!=hipSuccess)ok=false;
    for(auto e:execs)if(hipGraphExecDestroy(e)!=hipSuccess)ok=false;
    for(auto g:graphs)if(hipGraphDestroy(g)!=hipSuccess)ok=false;
    if(stream&&hipStreamDestroy(stream)!=hipSuccess)ok=false;
    for(auto p:buffers)if(hipFree(p)!=hipSuccess)ok=false;
    buffers.clear();events.clear();execs.clear();graphs.clear();stream=nullptr;return ok;}
};
template<class T>static void put(T*d,const std::vector<T>&v){hip(hipMemcpy(d,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));}
template<class T>static std::vector<T>get(const T*d,size_t n){std::vector<T>v(n);hip(hipMemcpy(v.data(),d,n*sizeof(T),hipMemcpyDeviceToHost));return v;}
template<class T>static bool same(const std::vector<T>&a,const std::vector<T>&b){return a.size()==b.size()&&!std::memcmp(a.data(),b.data(),a.size()*sizeof(T));}
template<class T>static std::vector<T>blank(size_t n){std::vector<T>v(n);std::memset(v.data(),0xa5,n*sizeof(T));return v;}
static void write(gzFile f,const void*p,size_t n){auto*b=static_cast<const char*>(p);while(n){unsigned z=unsigned(std::min(n,size_t(1<<20)));need(gzwrite(f,b,z)==int(z),"Archive write failed");b+=z;n-=z;}}
static unsigned graph_bindings(hipGraph_t graph,unsigned expected_nodes,unsigned mode,int variant){
  size_t count=0;hip(hipGraphGetNodes(graph,nullptr,&count));need(count==expected_nodes,"Wrong graph node count");
  std::vector<hipGraphNode_t>nodes(count);hip(hipGraphGetNodes(graph,nodes.data(),&count));
  unsigned native=0,candidate=0;
  for(auto node:nodes){hipGraphNodeType type;hip(hipGraphNodeGetType(node,&type));need(type==hipGraphNodeTypeKernel,"Unexpected graph operation");hipKernelNodeParams p{};hip(hipGraphKernelNodeGetParams(node,&p));
    if(p.func==lie_qualify_hc_mix_function(false,mode==1))++native;
    else if(p.func==lie_qualify_hc_mix_function(true,mode==1))++candidate;
    else need(false,"Wrong captured numerical function");
    need(p.blockDim.x==512&&p.blockDim.y==1&&p.blockDim.z==1&&p.gridDim.y==40,"Wrong captured launch geometry");
  }
  need(variant<0?(native==1&&candidate==1):(variant?candidate:native)==expected_nodes,"Wrong selected graph variant");return unsigned(count);
}
struct Case {
  unsigned n,mode,pattern,id; std::vector<uint16_t>up,low;
  std::vector<float>norm,scales,gamma;
  uint16_t *du,*dl;float *dn,*ds,*dg;
  std::array<lie_qwen_hmp_binding,2>b;
  std::array<std::vector<float>,2>mixed;
  std::array<std::vector<uint16_t>,2>half;
  std::array<std::vector<uint8_t>,2>q8;
  Case(Device&d,unsigned rows,unsigned route,unsigned p,unsigned serial):n(rows),mode(route),pattern(p),id(serial){
    up=blank<uint16_t>(D*K+2*G);low=blank<uint16_t>(size_t(n)*K+2*G);
    norm=blank<float>(size_t(n)*D+2*G);scales=blank<float>(size_t(n)*4+2*G);gamma=blank<float>(D+2*G);
    uint32_t seed=0x1951u+serial*673;
    for(size_t j=G;j<up.size()-G;++j){auto r=rng(seed);up[j]=uint16_t((r&0x8000)|((7+r%5)<<10)|(r&1023));if(p==1)up[j]=0;if(p==2)up[j]=uint16_t((r&1)?0x2400:0xa400);}
    for(size_t j=G;j<low.size()-G;++j){auto r=rng(seed);low[j]=uint16_t((r&0x8000)|((8+r%5)<<10)|(r&1023));if(p==1)low[j]=0;if(p==3)low[j]=uint16_t((r&0x8000)|(1+r%1023));}
    for(size_t j=G;j<norm.size()-G;++j){norm[j]=float(int(rng(seed)%65537)-32768)/32768.f;if(p==1)norm[j]=0;}
    for(size_t j=G;j<scales.size()-G;++j)scales[j]=.5f+float(rng(seed)%65537)/65536.f;
    for(size_t j=G;j<gamma.size()-G;++j)gamma[j]=.75f+float(rng(seed)%65537)/65536.f;
    du=d.take<uint16_t>(up.size());dl=d.take<uint16_t>(low.size());dn=d.take<float>(norm.size());ds=d.take<float>(scales.size());dg=d.take<float>(gamma.size());
    put(du,up);put(dl,low);put(dn,norm);put(ds,scales);put(dg,gamma);
    for(unsigned v=0;v<2;++v){
      auto&x=b[v];x={};x.rows=n;x.deferred=mode==1;x.q8=mode==0;
      x.span[LIE_QWEN_HMP_UP]={du+G,D*K*2};x.span[LIE_QWEN_HMP_LOW]={dl+G,size_t(n)*K*2};x.span[LIE_QWEN_HMP_NORM]={dn+G,size_t(n)*D*4};
      x.span[LIE_QWEN_HMP_SCALES]={ds+G,size_t(n)*4*4};x.span[LIE_QWEN_HMP_GAMMA]={dg+G,D*4};
      mixed[v]=blank<float>(size_t(n)*H+2*G);half[v]=blank<uint16_t>(size_t(n)*H+2*G);
      q8[v]=blank<uint8_t>(((n+15)/16)*80*576+2*G);
      auto*f=d.take<float>(mixed[v].size());auto*h=d.take<uint16_t>(half[v].size());auto*q=d.take<uint8_t>(q8[v].size());
      put(f,mixed[v]);put(h,half[v]);put(q,q8[v]);x.span[LIE_QWEN_HMP_MIX]={f+G,size_t(n)*H*4};x.span[LIE_QWEN_HMP_HALF]={h+G,size_t(n)*H*2};x.span[LIE_QWEN_HMP_Q8]={q+G,q8[v].size()-2*G};
      need(lie_qwen_hmp_valid(&x),"Valid binding refused");
    }
  }
  void launch(Device&d,unsigned v){need(lie_qualify_hc_mix_parallel(&b[v],v,d.stream),"HC launch refused");}
  void collect(){for(unsigned v=0;v<2;++v){mixed[v]=get(static_cast<float*>(b[v].span[LIE_QWEN_HMP_MIX].data)-G,mixed[v].size());half[v]=get(static_cast<uint16_t*>(b[v].span[LIE_QWEN_HMP_HALF].data)-G,half[v].size());q8[v]=get(static_cast<uint8_t*>(b[v].span[LIE_QWEN_HMP_Q8].data)-G,q8[v].size());}}
  void equal(){collect();need(same(mixed[0],mixed[1])&&same(half[0],half[1])&&same(q8[0],q8[1]),"Full native/candidate outputs differ");
    for(size_t j=G;j<mixed[0].size()-G;++j)need(std::isfinite(mixed[0][j])&&(half[0][j]&0x7c00)!=0x7c00,"Nonfinite output");
    for(auto*vec:{reinterpret_cast<const uint8_t*>(mixed[0].data()),reinterpret_cast<const uint8_t*>(half[0].data())})
      for(size_t j=0;j<G;++j)need(vec[j]==0xa5,"Leading guard changed");
    auto guard=[](const auto&v){const auto*p=reinterpret_cast<const uint8_t*>(v.data());const size_t width=sizeof(v[0]),bytes=v.size()*width;for(size_t j=0;j<G*width;++j)need(p[j]==0xa5&&p[bytes-1-j]==0xa5,"Output guard changed");};
    guard(mixed[0]);guard(half[0]);guard(q8[0]);
    if(mode)for(auto v:q8[0])need(v==0xa5,"Unused Q8 output changed");
  }
  void immutable(){need(same(get(du,up.size()),up)&&same(get(dl,low.size()),low)&&same(get(dn,norm.size()),norm)&&same(get(ds,scales.size()),scales)&&same(get(dg,gamma.size()),gamma),"Immutable operand modified");}
  void retain(gzFile f){equal();uint64_t header[]={id,n,mode,pattern,mixed[0].size(),half[0].size(),q8[0].size(),16};write(f,header,sizeof(header));
    for(unsigned v=0;v<2;++v)write(f,mixed[v].data(),mixed[v].size()*4);
    for(unsigned v=0;v<2;++v)write(f,half[v].data(),half[v].size()*2);
    for(unsigned v=0;v<2;++v)write(f,q8[v].data(),q8[v].size());
    for(uint64_t j=0;j<16;++j){uint64_t idx=(j*104729u+id*193u)%(size_t(n)*H),t=idx/H,h=idx%H;write(f,&idx,8);write(f,low.data()+G+t*K,K*2);
      for(unsigned s=0;s<4;++s)write(f,up.data()+G+(s*H+h)*K,K*2);
      for(unsigned s=0;s<4;++s){float x[]={norm[G+t*D+s*H+h],scales[G+t*4+s],gamma[G+s*H+h]};write(f,x,sizeof(x));}
    }
    std::printf("{\"case\":%u,\"rows\":%u,\"mode\":%u,\"pattern\":%u,\"full_arrays\":3,\"exact_bits\":true}\n",id,n,mode,pattern);std::fflush(stdout);
  }
};
int main(int argc,char**argv){
  if(argc==2&&!std::strcmp(argv[1],"--build-info")){std::printf("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"hc-mix-parallel\",\"performance_assessed\":false,\"warmup_graphs_per_arm\":%u,\"timed_graphs_per_arm\":%u}\n",WarmGraphs,TimedGraphs);return 0;}
  if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
  int fd=open(argv[2],O_CREAT|O_EXCL|O_WRONLY,0600);if(fd<0)return 2;gzFile archive=gzdopen(fd,"wb1");if(!archive){close(fd);return 2;}
  unsigned cases=0,replays=0,timed=0,refused=0,bindings=0;bool complete=false,retired=true;
  try{
    hipDeviceProp_t prop{};hip(hipGetDeviceProperties(&prop,0));need(!std::strncmp(prop.gcnArchName,"gfx1151",7)&&prop.warpSize==32,"Unexpected GPU");write(archive,"LIEHMP01",8);
    for(unsigned mode=0;mode<2;++mode){
      for(unsigned n:{16u,17u,95u,96u,127u,128u,2047u,2048u,2049u}){Device d;hip(hipStreamCreateWithFlags(&d.stream,hipStreamNonBlocking));Case c(d,n,mode,0,cases++);c.launch(d,0);c.launch(d,1);hip(hipStreamSynchronize(d.stream));c.retain(archive);c.immutable();retired=d.close()&&retired;}
      for(unsigned pattern=1;pattern<=3;++pattern){Device d;hip(hipStreamCreateWithFlags(&d.stream,hipStreamNonBlocking));Case c(d,96,mode,pattern,cases++);c.launch(d,0);c.launch(d,1);hip(hipStreamSynchronize(d.stream));c.retain(archive);c.immutable();retired=d.close()&&retired;}
      Device d;hip(hipStreamCreateWithFlags(&d.stream,hipStreamNonBlocking));Case c(d,96,mode,0,cases);
      hipGraph_t graph;hip(hipStreamBeginCapture(d.stream,hipStreamCaptureModeThreadLocal));c.launch(d,0);c.launch(d,1);hip(hipStreamEndCapture(d.stream,&graph));d.graphs.push_back(graph);bindings+=graph_bindings(graph,2,mode,-1);hipGraphExec_t exec;hip(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));d.execs.push_back(exec);
      for(unsigned replay=0;replay<3;++replay){for(size_t i=G;i<c.norm.size()-G;++i)c.norm[i]*=-.9375f;put(c.dn,c.norm);hip(hipGraphLaunch(exec,d.stream));hip(hipStreamSynchronize(d.stream));c.id=cases++;c.retain(archive);c.immutable();++replays;}
      auto invalid=c.b[1];invalid.rows=0;need(!lie_qualify_hc_mix_parallel(&invalid,true,d.stream),"Invalid rows admitted");++refused;
      invalid=c.b[1];invalid.span[LIE_QWEN_HMP_MIX].data=invalid.span[LIE_QWEN_HMP_NORM].data;need(!lie_qualify_hc_mix_parallel(&invalid,true,d.stream),"Alias admitted");++refused;c.equal();retired=d.close()&&retired;
      Device t;hip(hipStreamCreateWithFlags(&t.stream,hipStreamNonBlocking));std::array<std::unique_ptr<Case>,3>banks;
      std::array<std::vector<float>,3> reference_f32;
      std::array<std::vector<uint16_t>,3> reference_f16;
      std::array<std::vector<uint8_t>,3> reference_q8;
      for(unsigned bank=0;bank<3;++bank){banks[bank]=std::make_unique<Case>(t,2048,mode,0,cases++);banks[bank]->launch(t,0);banks[bank]->launch(t,1);hip(hipStreamSynchronize(t.stream));banks[bank]->retain(archive);reference_f32[bank]=banks[bank]->mixed[0];reference_f16[bank]=banks[bank]->half[0];reference_q8[bank]=banks[bank]->q8[0];}
      std::array<hipGraphExec_t,2> chains;
      for(unsigned v=0;v<2;++v){hipGraph_t g;hip(hipStreamBeginCapture(t.stream,hipStreamCaptureModeThreadLocal));for(auto&b:banks)b->launch(t,v);hip(hipStreamEndCapture(t.stream,&g));t.graphs.push_back(g);bindings+=graph_bindings(g,3,mode,int(v));hipGraphExec_t e;hip(hipGraphInstantiate(&e,g,nullptr,nullptr,0));t.execs.push_back(e);chains[v]=e;}
      hipEvent_t begin,end;hip(hipEventCreate(&begin));hip(hipEventCreate(&end));t.events={begin,end};
      for(unsigned round=0;round<8;++round){float ms[2];for(unsigned order=0;order<2;++order){unsigned v=(round+order)%2;for(unsigned warm=0;warm<WarmGraphs;++warm)hip(hipGraphLaunch(chains[v],t.stream));hip(hipEventRecord(begin,t.stream));for(unsigned repeat=0;repeat<TimedGraphs;++repeat)hip(hipGraphLaunch(chains[v],t.stream));hip(hipEventRecord(end,t.stream));hip(hipEventSynchronize(end));hip(hipEventElapsedTime(&ms[v],begin,end));}
        for(unsigned bank=0;bank<3;++bank){auto&b=banks[bank];b->equal();need(same(b->mixed[0],reference_f32[bank])&&same(b->half[0],reference_f16[bank])&&same(b->q8[0],reference_q8[bank]),"Timed outputs differ from retained reference");timed+=2;}
        std::printf("{\"timing_round\":%u,\"mode\":%u,\"first\":%u,\"warmup\":%s,\"calls\":%u,\"parent_ms\":%.9g,\"candidate_ms\":%.9g,\"complete_arrays_equal\":true}\n",round,mode,round%2,round<2?"true":"false",3*TimedGraphs,ms[0],ms[1]);std::fflush(stdout);
      }
      for(auto&b:banks)b->immutable();retired=t.close()&&retired;
    }
    complete=true;
  }catch(const std::exception&e){std::fprintf(stderr,"HC parallel qualification: %s\n",e.what());}
  bool closed=gzclose(archive)==Z_OK;
  std::printf("{\"complete\":%s,\"cases\":%u,\"graph_replays\":%u,\"graph_kernel_bindings\":%u,\"timed_complete_arrays\":%u,\"refusals\":%u,\"retired\":%s,\"archive_closed\":%s,\"model_inference\":false}\n",complete?"true":"false",cases,replays,bindings,timed,refused,retired?"true":"false",closed?"true":"false");
  return complete&&cases==36&&replays==6&&bindings==16&&timed==96&&refused==4&&retired&&closed?0:1;
}
