// SPDX-License-Identifier: MIT
// Complete selected MoE/injection -> down -> deferred mixer, synthetic only.
#ifndef LIE_HCR_FIXTURE_TYPE_HEADER
#define LIE_HCR_FIXTURE_TYPE_HEADER "hc-register-chain.h"
#endif
#include LIE_HCR_FIXTURE_TYPE_HEADER
#ifndef LIE_HCR_FIXTURE_LAUNCH
#define LIE_HCR_FIXTURE_LAUNCH lie_qualify_hc_register_chain
#define LIE_HCR_FIXTURE_GRAPH(b,s,a,...) lie_hcr_graph_node(b,s,__VA_ARGS__)
#endif
#include "hc-register-chain-symbols.h"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "hc-fixture-resources.hpp"
#include <zlib.h>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <fcntl.h>
#include <memory>
#include <unistd.h>
namespace {
constexpr unsigned N=2048,H=2560,D=10240,K=320,G=16;
constexpr unsigned Warm=8,Timed=32;
struct Resources:Owned {
  bool& close_status;
  bool retired=false;
  explicit Resources(bool& status):close_status(status){}
  bool retire(){if(retired)return false;retired=true;
    const bool okay=close();close_status=close_status&&okay;return okay;}
  ~Resources(){if(!retired)(void)retire();}
};
using Bytes=std::vector<unsigned char>;
struct Buffer {
  unsigned width;size_t count;Bytes host;void *allocation,*data;
  Buffer(Resources& r,unsigned w,size_t n,void* borrowed=nullptr):
    width(w),count(n),host((n+2*G)*w,0xa5),
    allocation(borrowed?static_cast<unsigned char*>(borrowed)-G*w:
                       r.take<unsigned char>(host.size())),
    data(borrowed?borrowed:static_cast<unsigned char*>(allocation)+G*w){}
  void set(size_t i,float x) {
    if(width==4)std::memcpy(host.data()+(G+i)*4,&x,4);
    else {const uint16_t h=std::bit_cast<uint16_t>(__float2half_rn(x));
      std::memcpy(host.data()+(G+i)*2,&h,2);}
  }
  void upload(){check(hipMemcpy(allocation,host.data(),host.size(),hipMemcpyHostToDevice));}
  Bytes read()const {Bytes out(host.size());check(hipMemcpy(out.data(),allocation,out.size(),hipMemcpyDeviceToHost));return out;}
  size_t bytes()const{return count*width;}
};
uint32_t rng(uint32_t&x){x^=x<<13;x^=x>>17;x^=x<<5;return x;}
float random(uint32_t&x){return float(int(rng(x)%65537)-32768)/65536.f;}
void write(gzFile f,const void*p,size_t n) {
  const auto*b=static_cast<const unsigned char*>(p);
  while(n){const unsigned z=unsigned(std::min(n,size_t(1<<20)));
    require(gzwrite(f,b,z)==int(z),"Archive write failed");b+=z;n-=z;}
}
void checked(const Buffer& b,const Bytes& data) {
  require(data.size()==b.host.size(),"Array extent differs");
  for(size_t i=0;i<G*b.width;++i)
    require(data[i]==0xa5&&data[data.size()-1-i]==0xa5,"Physical allocation guard changed");
  for(size_t i=0;i<b.count;++i) {
    if(b.width==4) {float x;std::memcpy(&x,data.data()+(G+i)*4,4);require(std::isfinite(x),"Nonfinite F32");}
    else {uint16_t x;std::memcpy(&x,data.data()+(G+i)*2,2);require((x&0x7c00)!=0x7c00,"Nonfinite F16");}
  }
}
/* Published slots: residual,scales,shared half arena,injection,lowF32,lowF16,mix.
 * Do not invent a prefix guard inside the shared half arena. */
struct Case {
  Resources& r;unsigned bank,pattern,seed;
  std::array<std::unique_ptr<Buffer>,8> input;
  std::array<std::array<std::unique_ptr<Buffer>,7>,2> output;
  std::array<std::unique_ptr<Buffer>,2> gate_arena;
  lie_hcr_binding binding[2]{};
  std::array<std::array<Bytes,7>,2> saved;
  Case(Resources& rr,unsigned bb,unsigned pp,unsigned ss):r(rr),bank(bb),pattern(pp),seed(ss) {
    const size_t counts[]={size_t(N)*10*H,size_t(N)*10,size_t(N)*H,
      size_t(N)*513,D,4*D,K*D,D*K};
    const unsigned widths[]={2,4,4,4,4,4,2,2};
    for(unsigned i=0;i<8;++i)input[i]=std::make_unique<Buffer>(r,widths[i],counts[i]);
    const size_t oc[]={size_t(N)*D,size_t(N)*4,size_t(N)*D,size_t(N)*12,
      size_t(N)*K,size_t(N)*K,size_t(N)*H};
    const unsigned ow[]={4,4,2,4,4,2,4};
    for(unsigned arm=0;arm<2;++arm) {
      gate_arena[arm]=std::make_unique<Buffer>(r,4,size_t(N)*K+size_t(N)*4);
      for(unsigned i=0;i<7;++i) {
        void* borrowed=i==1?static_cast<unsigned char*>(gate_arena[arm]->data)+size_t(N)*K*4:
                       i==5?gate_arena[arm]->data:nullptr;
        output[arm][i]=std::make_unique<Buffer>(r,ow[i],oc[i],borrowed);
      }
      auto& p=binding[arm].producer;p.rows=N;p.hidden=H;p.streams=4;p.used=10;p.parts=3;p.gate_stride=513;
      Buffer* all[]={output[arm][0].get(),input[0].get(),input[1].get(),input[2].get(),
        input[3].get(),output[arm][3].get(),input[4].get(),output[arm][1].get(),
        output[arm][2].get(),input[5].get(),output[arm][3].get()};
      for(unsigned i=0;i<11;++i)p.buffer[i]={all[i]->data,all[i]->bytes()};
      Buffer* extra[]={input[6].get(),input[7].get(),output[arm][4].get(),
        output[arm][5].get(),output[arm][6].get()};
      for(unsigned i=0;i<5;++i)binding[arm].extra[i]={extra[i]->data,extra[i]->bytes()};
      require(lie_hcr_valid(&binding[arm]),"Complete chain binding refused");
    }
    fill(pp,ss);
  }
  void fill(unsigned pp,unsigned ss) {
    pattern=pp;seed=ss;uint32_t state=ss;
    for(unsigned kind=0;kind<8;++kind) {
      auto& b=*input[kind];
      for(size_t i=0;i<b.count;++i) {
        float x=random(state);
        if(kind==1)x*=.125f;else if(kind==2)x*=.125f;
        else if(kind==3)x*=8;else if(kind==4)x=1+x*.25f;
        else if(kind==5)x*=.03125f;else if(kind==6||kind==7)x*=.03125f;
        if(pp==1&&(kind==0||kind==2))x=0;
        if(pp==2&&(kind==6||kind==7))x=(i&1)?-.015625f:.015625f;
        if(pp==3&&kind==0)x=std::ldexp(x,-20);
        b.set(i,x);
      }
      b.upload();
    }
    for(unsigned arm=0;arm<2;++arm)for(unsigned slot=0;slot<7;++slot) {
      auto& b=*output[arm][slot];
      if(slot==0||slot==3) {
        uint32_t local=ss+slot*719;
        for(size_t i=0;i<b.count;++i)b.set(i,(pp==1&&slot==0)?0:random(local)*(slot==3?8:1));
      } else {
        std::memset(b.host.data()+G*b.width,arm?0x5a:0xa5,b.bytes());
      }
    }
    reset(0);reset(1);
  }
  void reset(unsigned arm){gate_arena[arm]->upload();for(auto& b:output[arm])b->upload();}
  void launch(unsigned arm){require(LIE_HCR_FIXTURE_LAUNCH(&binding[arm],arm,r.stream),"Chain enqueue refused");}
  void immutable(){for(const auto& b:input)require(b->read()==b->host,"Immutable input or guard modified");}
  void retain(gzFile f,unsigned serial,unsigned kind,unsigned iterations,bool keep_golden) {
    const uint64_t header[]={serial,N,kind,bank,pattern,seed,iterations,8,16};write(f,header,sizeof(header));
    for(unsigned slot=0;slot<7;++slot) {
      auto a=output[0][slot]->read(),b=output[1][slot]->read();
      checked(*output[0][slot],a);checked(*output[1][slot],b);
      require(a==b,"Complete selected chain outputs differ");
      auto bad=b;bad[(G+output[1][slot]->count/2)*output[1][slot]->width]^=1;
      require(a!=bad,"Array corruption not detected");
      if(keep_golden)saved[0][slot]=a;
      else if(kind==3)require(a==saved[0][slot],"Timed output differs from retained continuation");
      const uint64_t shape[]={slot,output[0][slot]->width,output[0][slot]->count+2*G};write(f,shape,sizeof(shape));
      write(f,a.data(),a.size());write(f,b.data(),b.size());
      saved[1][slot]=std::move(a);
    }
    auto arena0=gate_arena[0]->read(),arena1=gate_arena[1]->read();
    require(arena0==arena1,"Physical HC-gate arenas differ");
    for(size_t i=0;i<G*4;++i)
      require(arena0[i]==0xa5&&arena0[arena0.size()-1-i]==0xa5,"HC-gate outer guard changed");
    for(size_t i=G*4+size_t(N)*K*2;i<G*4+size_t(N)*K*4;++i)
      require(arena0[i]==0xa5,"HC-gate inactive gap changed");
    const uint64_t arena_shape[]={7,1,arena0.size()};write(f,arena_shape,sizeof(arena_shape));
    write(f,arena0.data(),arena0.size());write(f,arena1.data(),arena1.size());
    for(unsigned slot:{4u,5u})write(f,input[slot]->host.data(),input[slot]->host.size());
    for(unsigned row:{0u,1u,160u,319u})
      write(f,input[6]->host.data()+(G+size_t(row)*D)*2,D*2);
    for(uint64_t j=0;j<16;++j) {
      const uint64_t at=(j*104729+serial*193)%(size_t(N)*H);write(f,&at,8);
      for(unsigned s=0;s<4;++s)
        write(f,input[7]->host.data()+(G+(s*H+at%H)*K)*2,K*2);
    }
    std::printf("{\"record\":%u,\"kind\":%u,\"bank\":%u,\"pattern\":%u,\"seed\":%u,\"iterations\":%u,\"GPU_full_array_pairs\":8,\"shared_half_arena\":true,\"shared_gate_arena\":true,\"inplace_inject\":true}\n",
      serial,kind,bank,pattern,seed,iterations);std::fflush(stdout);
  }
};
const char* symbol(unsigned stage,unsigned arm) {
  return stage==0?HCR_PRODUCER:stage==1?HCR_DOWN:arm?HCR_CANDIDATE:HCR_NATIVE;
}
void graph_check(hipGraph_t graph,unsigned serial,const std::vector<const Case*>& cases,
                 const std::vector<unsigned>& arms,hipStream_t stream) {
  size_t count=0,roots=0,edges=0;check(hipGraphGetNodes(graph,nullptr,&count));
  check(hipGraphGetRootNodes(graph,nullptr,&roots));check(hipGraphGetEdges(graph,nullptr,nullptr,&edges));
  require(cases.size()==arms.size()&&count==cases.size()*3&&roots==1&&edges==count-1,"Graph extent/order differs");
  hipGraphNode_t node{};check(hipGraphGetRootNodes(graph,&node,&roots));
  for(unsigned i=0;i<count;++i) {
    const unsigned stage=i%3,arm=arms[i/3];const auto& b=cases[i/3]->binding[arm];
    hipGraphNodeType type{};check(hipGraphNodeGetType(node,&type));require(type==hipGraphNodeTypeKernel,"Unexpected graph operation");
    hipKernelNodeParams p{};check(hipGraphKernelNodeGetParams(node,&p));
    const char* name=hipKernelNameRefByPtr(p.func,stream);
    require(name&&!std::strcmp(name,symbol(stage,arm))&&p.extra==nullptr,"Captured function differs");
    const uint32_t grid[]={p.gridDim.x,p.gridDim.y,p.gridDim.z},block[]={p.blockDim.x,p.blockDim.y,p.blockDim.z};
    require(LIE_HCR_FIXTURE_GRAPH(&b,stage,arm,const_cast<const void*const*>(p.kernelParams),lie_hcr_argc(stage),grid,block,p.sharedMemBytes),"Captured argument values differ");
    std::printf("{\"graph\":%u,\"node\":%u,\"stage\":%u,\"arm\":%u,\"bank\":%u,\"symbol\":\"%s\",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"dynamic_lds\":%u,\"spans\":[",
      serial,i,stage,arm,cases[i/3]->bank,name,grid[0],grid[1],grid[2],block[0],block[1],block[2],p.sharedMemBytes);
    for(unsigned j=0;j<16;++j) {
      const auto ptr=j<11?b.producer.buffer[j].data:b.extra[j-11].data;
      const auto size=j<11?b.producer.buffer[j].bytes:b.extra[j-11].bytes;
      std::printf("%s[%llu,%llu]",j?",":"",(unsigned long long)(uintptr_t)ptr,(unsigned long long)size);
    }
    std::fputs("],\"arguments\":[",stdout);
    for(unsigned j=0;j<lie_hcr_argc(stage);++j) {
      uint64_t value=0;std::memcpy(&value,p.kernelParams[j],lie_hcr_arg_width(stage,j));
      std::printf("%s%llu",j?",":"",(unsigned long long)value);
    }
    std::puts("]}");size_t next_count=0;check(hipGraphNodeGetDependentNodes(node,nullptr,&next_count));
    require(next_count==(i+1==count?0u:1u),"Graph dependency fanout differs");
    if(next_count){hipGraphNode_t next;check(hipGraphNodeGetDependentNodes(node,&next,&next_count));
      std::printf("{\"graph_edge\":%u,\"from\":%u,\"to\":%u}\n",serial,i,i+1);node=next;}
  }
}
unsigned refusals(Case& c) {
  unsigned n=0;
  auto reject=[&](const lie_hcr_binding& b){require(!LIE_HCR_FIXTURE_LAUNCH(&b,1,c.r.stream),"Invalid chain admitted");++n;};
  for(unsigned slot=0;slot<5;++slot){auto b=c.binding[1];b.extra[slot].data=nullptr;reject(b);}
  auto b=c.binding[1];b.producer.rows=2047;reject(b);
  b=c.binding[1];b.producer.buffer[10]=b.producer.buffer[0];reject(b);
  b=c.binding[1];b.extra[4]=b.extra[2];reject(b);
  b=c.binding[1];--b.extra[0].bytes;reject(b);
  b=c.binding[1];b.producer.used=9;reject(b);
  b=c.binding[1];b.producer.buffer[LIE_QWEN_HMN_WEIGHTS].data=
    static_cast<unsigned char*>(b.extra[LIE_HCR_LOW_HALF].data)+size_t(N)*K*2;reject(b);
  b=c.binding[1];b.producer.buffer[LIE_QWEN_HMN_SCALES].data=b.producer.buffer[0].data;reject(b);
  for(unsigned arm=0;arm<2;++arm)for(auto& slot:c.output[arm])
    require(slot->read()==slot->host,"Refusal modified a publication");
  return n;
}
}
int main(int argc,char** argv) {
  if(argc==2&&!std::strcmp(argv[1],"--build-info")) {
#if defined(LIE_HCN_NATIVE_COMPARISON)
    std::puts("{\"operator\":\"hc-native-chain\",\"target\":\"gfx1151\",\"rows\":2048,\"control_arm\":0,\"candidate_arm\":1,\"grid\":[16,40,1],\"threads\":512,\"selected_issue_fence_producer\":true,\"shared_half_arena\":true,\"shared_gate_arena\":true,\"inplace_inject\":true,\"full_chain_timing\":true,\"warm_graphs\":8,\"timed_graphs\":32,\"banks\":3,\"model_inference\":false}");
    return 0;
#elif defined(LIE_HCL_CONTROL_ARM)
    std::printf("{\"operator\":\"hc-local-chain\",\"comparison\":\"%s\",\"control_arm\":%u,\"candidate_arm\":2,\"target\":\"gfx1151\",\"rows\":2048,\"selected_issue_fence_producer\":true,\"shared_half_arena\":true,\"shared_gate_arena\":true,\"inplace_inject\":true,\"full_chain_timing\":true,\"warm_graphs\":8,\"timed_graphs\":32,\"banks\":3,\"model_inference\":false}\n",
      LIE_HCL_CONTROL_ARM==0?"native-local":"matched-local",unsigned(LIE_HCL_CONTROL_ARM));
    return 0;
#else
    std::puts("{\"operator\":\"hc-register-chain\",\"target\":\"gfx1151\",\"rows\":2048,\"selected_issue_fence_producer\":true,\"shared_half_arena\":true,\"shared_gate_arena\":true,\"inplace_inject\":true,\"full_chain_timing\":true,\"warm_graphs\":8,\"timed_graphs\":32,\"banks\":3,\"model_inference\":false}");return 0;
#endif
  }
  if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
  const int fd=open(argv[2],O_CREAT|O_EXCL|O_WRONLY,0600);if(fd<0)return 2;
  gzFile archive=gzdopen(fd,"wb1");if(!archive){close(fd);return 2;}
  unsigned serial=0,replays=0,rejected=0;bool success=false,retired=true;
  try {
    hipDeviceProp_t prop{};check(hipGetDeviceProperties(&prop,0));
    require(!std::strncmp(prop.gcnArchName,"gfx1151",7)&&prop.warpSize==32,"Unexpected target");
    write(archive,"LIEHCR03",8);
    for(unsigned pattern=0;pattern<4;++pattern) {
      Resources r(retired);check(hipStreamCreateWithFlags(&r.stream,hipStreamNonBlocking));
      Case c(r,0,pattern,139+pattern*617);if(!pattern)rejected=refusals(c);
      c.launch(0);c.launch(1);check(hipStreamSynchronize(r.stream));
      c.retain(archive,serial++,0,1,false);c.immutable();retired=r.retire()&&retired;
    }
    {
      Resources r(retired);check(hipStreamCreateWithFlags(&r.stream,hipStreamNonBlocking));Case c(r,0,0,1709);
      hipGraph_t graph;check(hipStreamBeginCapture(r.stream,hipStreamCaptureModeThreadLocal));
      c.launch(0);c.launch(1);check(hipStreamEndCapture(r.stream,&graph));r.graphs.push_back(graph);
      graph_check(graph,0,{&c,&c},{0,1},r.stream);
      hipGraphExec_t exec;check(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));r.execs.push_back(exec);
      Bytes previous;
      for(unsigned replay=0;replay<3;++replay) {
        c.fill(replay==2?1:0,5101+replay*617);
        check(hipGraphLaunch(exec,r.stream));check(hipStreamSynchronize(r.stream));
        c.retain(archive,serial++,1,1,false);c.immutable();
        require(c.saved[1][6]!=previous,"Changed graph input retained stale mix");previous=c.saved[1][6];++replays;
      }
      retired=r.retire()&&retired;
    }
    {
      Resources r(retired);check(hipStreamCreateWithFlags(&r.stream,hipStreamNonBlocking));
      std::array<std::unique_ptr<Case>,3> banks;
      for(unsigned bank=0;bank<3;++bank) {
        banks[bank]=std::make_unique<Case>(r,bank,0,8101+bank*617);
        banks[bank]->launch(0);banks[bank]->launch(1);
        banks[bank]->retain(archive,serial++,2,1,false);
      }
      std::array<hipGraphExec_t,2> exec;
      for(unsigned arm=0;arm<2;++arm) {
        hipGraph_t graph;check(hipStreamBeginCapture(r.stream,hipStreamCaptureModeThreadLocal));
        for(auto& c:banks)c->launch(arm);
        check(hipStreamEndCapture(r.stream,&graph));r.graphs.push_back(graph);
        graph_check(graph,arm+1,{banks[0].get(),banks[1].get(),banks[2].get()},{arm,arm,arm},r.stream);
        check(hipGraphInstantiate(&exec[arm],graph,nullptr,nullptr,0));r.execs.push_back(exec[arm]);
      }
      hipEvent_t start,end;check(hipEventCreate(&start));check(hipEventCreate(&end));r.events={start,end};
      for(unsigned round=0;round<8;++round) {
        float ms[2]{};
        for(unsigned order=0;order<2;++order) {
          const unsigned arm=(round+order)%2;for(auto& c:banks)c->reset(arm);
          for(unsigned warm=0;warm<Warm;++warm)check(hipGraphLaunch(exec[arm],r.stream));
          check(hipEventRecord(start,r.stream));
          for(unsigned i=0;i<Timed;++i)check(hipGraphLaunch(exec[arm],r.stream));
          check(hipEventRecord(end,r.stream));check(hipEventSynchronize(end));check(hipEventElapsedTime(&ms[arm],start,end));
        }
        for(auto& c:banks)c->retain(archive,serial++,3,Warm+Timed,round==0);
        std::printf("{\"timing_round\":%u,\"first\":%u,\"warmup\":%s,\"calls\":96,\"conditioning_calls\":24,\"parent_ms\":%.9g,\"candidate_ms\":%.9g,\"complete_arrays_equal\":true}\n",
          round,round%2,round<2?"true":"false",ms[0],ms[1]);std::fflush(stdout);
      }
      for(auto& c:banks)c->immutable();retired=r.retire()&&retired;
    }
    success=serial==34&&replays==3&&rejected==12&&retired;
  }catch(const std::exception& e){std::fprintf(stderr,"HC register chain: %s\n",e.what());}
  const bool closed=gzclose(archive)==Z_OK;
  std::printf("{\"complete\":%s,\"records\":%u,\"graph_replays\":%u,\"refusals\":%u,\"retired\":%s,\"archive_closed\":%s,\"model_inference\":false}\n",
    success?"true":"false",serial,replays,rejected,retired?"true":"false",closed?"true":"false");
  return success&&closed?0:1;
}
