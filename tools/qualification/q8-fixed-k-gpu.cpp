// SPDX-License-Identifier: MIT
// Exact selected depth10 parent versus constant K2560, with full encoded operands.
#include "lie/hip_qwen_vector.h"
#include <hip/hip_runtime_api.h>
#include <zlib.h>
#include <fcntl.h>
#include <unistd.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <vector>
static void check(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
static void require(bool b,const char*s){if(!b)throw std::runtime_error(s);}
struct Weight {uint16_t d;int8_t q[32];};
struct alignas(4) Input {uint16_t ds[2];int8_t q[32];};
static_assert(sizeof(Weight)==34&&sizeof(Input)==36);
struct Owned {
 std::vector<void*>buffers;hipStream_t stream=nullptr;
 std::vector<hipGraph_t>graphs;std::vector<hipGraphExec_t>execs;std::vector<hipEvent_t>events;
 template<class T>T*take(size_t n){void*p=nullptr;check(hipMalloc(&p,n*sizeof(T)));buffers.push_back(p);return static_cast<T*>(p);}
 bool close(){bool ok=hipDeviceSynchronize()==hipSuccess;
  for(auto e:events)if(hipEventDestroy(e)!=hipSuccess)ok=false;
  for(auto e:execs)if(hipGraphExecDestroy(e)!=hipSuccess)ok=false;
  for(auto g:graphs)if(hipGraphDestroy(g)!=hipSuccess)ok=false;
  if(stream&&hipStreamDestroy(stream)!=hipSuccess)ok=false;
  for(auto p:buffers)if(hipFree(p)!=hipSuccess)ok=false;return ok;}
};
static uint32_t rng(uint32_t&x){x^=x<<13;x^=x>>17;x^=x<<5;return x;}
static double half(uint16_t h){const unsigned e=(h>>10)&31,f=h&1023;double v=e?std::ldexp(1.0+f/1024.0,int(e)-15):std::ldexp(double(f),-24);return h&0x8000?-v:v;}
template<class T>static void put(T*d,const std::vector<T>&v){check(hipMemcpy(d,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));}
template<class T>static std::vector<T>get(const T*d,size_t n){std::vector<T>v(n);check(hipMemcpy(v.data(),d,n*sizeof(T),hipMemcpyDeviceToHost));return v;}
template<class T>static bool unchanged(const T*d,const std::vector<T>&v){auto x=get(d,v.size());return std::memcmp(x.data(),v.data(),v.size()*sizeof(T))==0;}
static uint64_t diff(const std::vector<float>&a,const std::vector<float>&b){require(a.size()==b.size(),"Span mismatch");uint64_t n=0;for(size_t i=0;i<a.size();++i)n+=std::bit_cast<uint32_t>(a[i])!=std::bit_cast<uint32_t>(b[i]);return n;}
static uint64_t oracle(const std::vector<Weight>&w,const std::vector<Input>&x,const std::vector<float>&out,unsigned n,unsigned m,unsigned k,size_t g,double&maximum){uint64_t bad=0;const unsigned stride=(k+511)/512*16;
 for(unsigned t=0;t<n;++t)for(unsigned r:{0u,1u<m?1u:0u,m/2,m-1}){
  double sum=0,abs=0;
  for(unsigned b=0;b<k/32;++b){const auto&a=w[g+size_t(r)*(k/32)+b];const auto&v=x[g+t*stride+b];double scale=half(a.d)*half(v.ds[0]);
   for(unsigned j=0;j<32;++j){double p=scale*int(a.q[j])*int(v.q[j]);sum+=p;abs+=std::abs(p);}}
  double error=std::abs(double(out[g+t*m+r])-sum);maximum=std::max(maximum,error);bad+=!std::isfinite(error)||error>abs*1e-5+1e-9;
 }return bad;}

static void bytes(gzFile f,const void*p,size_t n){require(gzwrite(f,p,unsigned(n))==int(n),"Archive write failed");}
static constexpr unsigned G=16,K=2560,MaxM=16384,Stride=80;
#if defined(LIE_QWEN_Q8_K_COOPERATIVE_DIAGNOSTIC) && LIE_QWEN_Q8_K_COOPERATIVE_DIAGNOSTIC
static constexpr auto CandidateQ8=lie_hip_qwen_q8_vector_k_cooperative;
static constexpr bool kCooperative=true;
static constexpr const char *kCandidateTiming="k_cooperative_ms";
#else
static constexpr auto CandidateQ8=lie_hip_qwen_q8_vector_fixed_k;
static constexpr bool kCooperative=false;
static constexpr const char *kCandidateTiming="fixed_k_ms";
#endif
static void record(gzFile f,uint64_t id,unsigned m,unsigned kind,unsigned ref,
                   const std::vector<Weight>&w,const std::vector<Input>&x,
                   const std::vector<float>&a,const std::vector<float>&b) {
 uint64_t header[8]={id,m,kind,ref,kind==2?0:w.size(),kind==2?0:x.size(),a.size(),0};
 bytes(f,header,sizeof(header));
 if(kind!=2){bytes(f,w.data(),w.size()*sizeof(Weight));bytes(f,x.data(),x.size()*sizeof(Input));}
 bytes(f,a.data(),a.size()*sizeof(float));bytes(f,b.data(),b.size()*sizeof(float));
}
int main(int argc,char**argv){
 if(argc==2&&!std::strcmp(argv[1],"--build-info")){
  std::printf("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"%s\",\"performance_assessed\":false}\n",kCooperative?"q8-ar-k-cooperative":"q8-ar-fixed-k");return 0;}
 if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
 int fd=open(argv[2],O_CREAT|O_EXCL|O_WRONLY,0600);if(fd<0)return 2;
 gzFile archive=gzdopen(fd,"wb1");if(!archive){close(fd);return 2;}
 Owned own;unsigned records=0,cases=0,refusals=0,graphs=0,timed=0;bool complete=false;
 try{
  hipDeviceProp_t device{};check(hipGetDeviceProperties(&device,0));
  require(!std::strncmp(device.gcnArchName,"gfx1151",7)&&device.warpSize==32,"Unexpected target");
  bytes(archive,"LIEQ8K01",8);
  auto*w=own.take<Weight>(size_t(MaxM)*Stride+2*G);auto*x=own.take<Input>(Stride+2*G);
  auto*a=own.take<float>(MaxM+2*G);auto*b=own.take<float>(MaxM+2*G);
  std::vector<Weight>hw;std::vector<Input>hx;std::vector<float>blank(MaxM+2*G,-83.125f);
  auto prepare=[&](unsigned pattern,unsigned m,unsigned salt=0){
   if constexpr(kCooperative){
    std::fill(blank.begin(),blank.end(),-83.125f);
    std::fill(blank.begin()+G,blank.begin()+G+m,std::bit_cast<float>(0x7fc0a5a5u));
   }
   hw.resize(size_t(m)*Stride+2*G);hx.resize(Stride+2*G);uint32_t seed=0x2812c7a5u+pattern+salt*317;
   for(auto&v:hw){auto q=rng(seed);v.d=uint16_t(((8+q%9)<<10)|(q&1023)|((q&1)?0x8000:0));
    if(pattern==3)v.d=uint16_t(1+q%1023);if(pattern==4)v.d=0;
    for(unsigned j=0;j<32;++j){v.q[j]=int8_t(rng(seed)&255);if(pattern==1)v.q[j]=j%2?-128:127;if(pattern==2&&j%5)v.q[j]=0;}}
   for(auto&v:hx){auto q=rng(seed);v.ds[0]=uint16_t(((8+q%9)<<10)|(q&1023));v.ds[1]=0;
    if(pattern==3)v.ds[0]=uint16_t(1+q%1023);
    for(unsigned j=0;j<32;++j){v.q[j]=int8_t(rng(seed)&255);if(pattern==1)v.q[j]=j%2?127:-128;if(pattern==2)v.q[j]=j%2?127:-127;}}
   put(w,hw);put(x,hx);
  };
  auto run=[&](const Weight*ww,const Input*xx,float*yy,unsigned m,bool fixed){
   lie_qwen_dense_request r{LIE_GGUF_Q8_0,K,m,1,false,0};
   int status=fixed?CandidateQ8(ww,xx,yy,&r,own.stream):
     lie_hip_qwen_q8_vector_lookahead(ww,xx,yy,&r,10,own.stream);
   require(status==0,"Q8 binding refused");
  };
  auto launch=[&](unsigned m){run(w+G,x+G,a+G,m,false);run(w+G,x+G,b+G,m,true);};
  auto verify=[&](unsigned m,bool graph){
   auto av=get(a,blank.size()),bv=get(b,blank.size());bool guards=true;
   for(size_t i=0;i<av.size();++i)if(i<G||i>=G+m)guards&=av[i]==blank[i]&&bv[i]==blank[i];else require(std::isfinite(av[i])&&std::isfinite(bv[i]),"Nonfinite output");
   double maximum=0;auto bad=oracle(hw,hx,bv,1,m,K,G,maximum);
   require(!diff(av,bv)&&guards&&!bad&&unchanged(w,hw)&&unchanged(x,hx),"Full output/oracle/guard/immutable mismatch");
   record(archive,records++,m,0,0,hw,hx,av,bv);
   std::printf("{\"case\":%u,\"m\":%u,\"graph\":%s,\"exact_bits\":true,\"guards\":true,\"inputs_unchanged\":true,\"fp64_max_abs\":%.9g}\n",cases++,m,graph?"true":"false",maximum);
  };
  check(hipStreamCreateWithFlags(&own.stream,hipStreamNonBlocking));
  for(unsigned m:{16384u,13312u})for(unsigned pattern=0;pattern<5;++pattern){
   prepare(pattern,m);put(a,blank);put(b,blank);launch(m);check(hipStreamSynchronize(own.stream));verify(m,false);
  }
  prepare(0,MaxM);
  hipGraph_t graph=nullptr;check(hipStreamBeginCapture(own.stream,hipStreamCaptureModeThreadLocal));launch(MaxM);
  check(hipStreamEndCapture(own.stream,&graph));own.graphs.push_back(graph);hipGraphExec_t exec=nullptr;
  if constexpr(kCooperative){
   size_t count=0;check(hipGraphGetNodes(graph,nullptr,&count));require(count==2,"Expected exactly two graph nodes");
   std::vector<hipGraphNode_t> nodes(count);check(hipGraphGetNodes(graph,nodes.data(),&count));
   unsigned parent=0,candidate=0;void* functions[2]{};
   for(size_t i=0;i<count;++i){
    hipGraphNodeType type{};check(hipGraphNodeGetType(nodes[i],&type));require(type==hipGraphNodeTypeKernel,"Unexpected non-kernel graph node");
    hipKernelNodeParams p{};check(hipGraphKernelNodeGetParams(nodes[i],&p));
    require(p.gridDim.x==MaxM&&p.gridDim.y==1&&p.gridDim.z==1&&p.blockDim.y==1&&p.blockDim.z==1,"Unexpected K-cooperation graph grid");
    if(p.blockDim.x==32)++parent;else if(p.blockDim.x==64)++candidate;else require(false,"Unexpected K-cooperation block size");
    functions[i]=p.func;
   }
   require(parent==1&&candidate==1&&functions[0]!=functions[1],"K-cooperation graph selected wrong function");
   std::puts("{\"dispatch_graph\":true,\"kernel_nodes\":2,\"block32\":1,\"block64\":1,\"distinct_functions\":2,\"grid_x\":16384}");
  }
  check(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));own.execs.push_back(exec);
  for(unsigned replay=0;replay<3;++replay){
   for(auto&v:hx){for(auto&q:v.q)q=int8_t(int(q)*3+int(replay)+7);v.ds[0]=uint16_t(0x3000+replay*32);}put(x,hx);
   put(a,blank);put(b,blank);check(hipGraphLaunch(exec,own.stream));check(hipStreamSynchronize(own.stream));verify(MaxM,true);++graphs;
  }
  lie_qwen_dense_request request{LIE_GGUF_Q8_0,K,MaxM,1,false,0};
  auto refused=[&](const void*wp,const void*xp,float*yp,const lie_qwen_dense_request*r){require(CandidateQ8(wp,xp,yp,r,own.stream)==-1,"Invalid candidate admitted");++refusals;};
  put(b,blank);
  refused(nullptr,x+G,b+G,&request);refused(w+G,nullptr,b+G,&request);refused(w+G,x+G,nullptr,&request);refused(w+G,x+G,b+G,nullptr);
  refused(reinterpret_cast<char*>(w+G)+1,x+G,b+G,&request);refused(w+G,reinterpret_cast<char*>(x+G)+2,b+G,&request);refused(w+G,x+G,reinterpret_cast<float*>(reinterpret_cast<char*>(b+G)+1),&request);
  request.prefill=true;refused(w+G,x+G,b+G,&request);request.prefill=false;request.rows=2;refused(w+G,x+G,b+G,&request);request.rows=1;
  for(unsigned m:{0u,1u,13311u,16383u,248320u}){request.m=m;refused(w+G,x+G,b+G,&request);}request.m=MaxM;
  request.k=2592;refused(w+G,x+G,b+G,&request);request.k=K;
  request.storage_type=LIE_GGUF_F16;refused(w+G,x+G,b+G,&request);
  check(hipStreamSynchronize(own.stream));require(unchanged(b,blank),"Rejected binding wrote output");
  // Each complete graph rotates three distinct44.56/36.21MB matrices.
  // Replays amortize event overhead; every round's full destinations are saved.
  for(unsigned m:{16384u,13312u}){
   std::array<Weight*,3>bw;std::array<Input*,3>bx;std::array<float*,3>ba,bb;
   std::array<std::vector<Weight>,3>sw;std::array<std::vector<Input>,3>sx;
   std::array<std::vector<float>,3>reference;std::array<unsigned,3>refids;
   for(unsigned bank=0;bank<3;++bank){
    prepare(0,m,bank+23);sw[bank]=hw;sx[bank]=hx;
    bw[bank]=own.take<Weight>(hw.size());bx[bank]=own.take<Input>(hx.size());
    ba[bank]=own.take<float>(blank.size());bb[bank]=own.take<float>(blank.size());
    put(bw[bank],hw);put(bx[bank],hx);put(ba[bank],blank);put(bb[bank],blank);
    run(bw[bank]+G,bx[bank]+G,ba[bank]+G,m,false);run(bw[bank]+G,bx[bank]+G,bb[bank]+G,m,true);
    check(hipStreamSynchronize(own.stream));reference[bank]=get(ba[bank],blank.size());auto out=get(bb[bank],blank.size());
    require(!diff(reference[bank],out),"Timing reference differs");refids[bank]=records;
    record(archive,records++,m,1,bank,hw,hx,reference[bank],out);
   }
   std::array<hipGraphExec_t,2>chain;
   for(unsigned mode=0;mode<2;++mode){
    hipGraph_t g=nullptr;check(hipStreamBeginCapture(own.stream,hipStreamCaptureModeThreadLocal));
    for(unsigned bank=0;bank<3;++bank)run(bw[bank]+G,bx[bank]+G,(mode?bb[bank]:ba[bank])+G,m,mode!=0);
    check(hipStreamEndCapture(own.stream,&g));own.graphs.push_back(g);hipGraphExec_t e=nullptr;
    check(hipGraphInstantiate(&e,g,nullptr,nullptr,0));own.execs.push_back(e);chain[mode]=e;
   }
   hipEvent_t begin=nullptr,end=nullptr;check(hipEventCreate(&begin));check(hipEventCreate(&end));own.events.push_back(begin);own.events.push_back(end);
   for(unsigned round=0;round<14;++round){
    float ms[2]{};
    for(unsigned order=0;order<2;++order){unsigned mode=(round+order)%2;
     check(hipEventRecord(begin,own.stream));for(unsigned repeat=0;repeat<32;++repeat)check(hipGraphLaunch(chain[mode],own.stream));
     check(hipEventRecord(end,own.stream));check(hipEventSynchronize(end));check(hipEventElapsedTime(&ms[mode],begin,end));
    }
    for(unsigned bank=0;bank<3;++bank){
     auto av=get(ba[bank],blank.size()),bv=get(bb[bank],blank.size());
     require(!diff(reference[bank],av)&&!diff(reference[bank],bv),"Timed complete array mismatch");
     record(archive,records++,m,2,refids[bank],{}, {},av,bv);timed+=2;
    }
    std::printf("{\"timing_round\":%u,\"m\":%u,\"warmup\":%s,\"first\":%u,\"calls\":96,\"parent_ms\":%.9g,\"%s\":%.9g}\n",round,m,round<2?"true":"false",round%2,ms[0],kCandidateTiming,ms[1]);
   }
   for(unsigned bank=0;bank<3;++bank)require(unchanged(bw[bank],sw[bank])&&unchanged(bx[bank],sx[bank]),"Timing operand mutated");
  }
  complete=true;
 }catch(const std::exception&e){std::fprintf(stderr,"Q8 fixed K: %s\n",e.what());}
 bool retired=own.close();bool closed=gzclose(archive)==Z_OK;
 std::printf("{\"complete\":%s,\"cases\":%u,\"records\":%u,\"graph_replays\":%u,\"refusals\":%u,\"timed_complete_arrays\":%u,\"closed\":%s,\"archive_closed\":%s,\"performance_assessed\":true}\n",complete?"true":"false",cases,records,graphs,refusals,timed,retired?"true":"false",closed?"true":"false");
 return complete&&cases==13&&records==103&&graphs==3&&refusals==16&&timed==168&&retired&&closed?0:1;
}
