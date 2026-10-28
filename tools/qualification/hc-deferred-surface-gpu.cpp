// SPDX-License-Identifier: MIT
// Synthetic complete deferred HC operator; never original-model throughput.
#define LIE_HC_DEFERRED_SURFACE_FIXTURE 1
#define LIE_HMP_STEADY_TIMING 1
#include "hc-mix-fixture.hpp"
#if defined(LIE_HC_DEFERRED_TILE_FIXTURE) && LIE_HC_DEFERRED_TILE_FIXTURE
#include "hc-deferred-tile-graph.h"
#define lie_qualify_hc_deferred_function lie_qualify_hc_deferred_tile_function
#define lie_qualify_hc_deferred_surface lie_qualify_hc_deferred_tile
#define lie_hds_graph_node lie_hdt_graph_node
#else
#include "hc-deferred-surface-graph.h"
#endif

static void poison_publications(Case& c,unsigned arm) {
  // Different active poison makes a missing store fail the full-array pair.
  // Native guard bytes and the intentionally unused Q8 allocation stay0xa5.
  std::memset(c.mixed[arm].data()+G,arm?0x5a:0xa5,(c.mixed[arm].size()-2*G)*sizeof(float));
  std::memset(c.half[arm].data()+G,arm?0x5a:0xa5,(c.half[arm].size()-2*G)*sizeof(uint16_t));
  put(static_cast<float*>(c.b[arm].span[LIE_QWEN_HMP_MIX].data)-G,c.mixed[arm]);
  put(static_cast<uint16_t*>(c.b[arm].span[LIE_QWEN_HMP_HALF].data)-G,c.half[arm]);
}

static unsigned checked_graph(hipGraph_t graph,unsigned serial,
    const std::vector<const lie_qwen_hmp_binding*>& bindings,
    const std::vector<unsigned>& arms,hipStream_t stream) {
  need(bindings.size()==arms.size()&&(arms.size()==2||arms.size()==3),"Graph scope");
  size_t n=0,roots=0,edges=0;
  hip(hipGraphGetNodes(graph,nullptr,&n));hip(hipGraphGetRootNodes(graph,nullptr,&roots));
  hip(hipGraphGetEdges(graph,nullptr,nullptr,&edges));
  need(n==arms.size()&&roots==1&&edges==n-1,"Graph extent/root/dependencies differ");
  hipGraphNode_t node{};hip(hipGraphGetRootNodes(graph,&node,&roots));
  for(unsigned i=0;i<n;++i) {
    hipGraphNodeType type{};hip(hipGraphNodeGetType(node,&type));
    need(type==hipGraphNodeTypeKernel,"Non-kernel graph node");
    hipKernelNodeParams p{};hip(hipGraphKernelNodeGetParams(node,&p));
    need(p.func==lie_qualify_hc_deferred_function(arms[i]),"Captured function differs");
    const char* name=hipKernelNameRefByPtr(p.func,stream);
#if defined(LIE_HC_DEFERRED_TILE_FIXTURE) && LIE_HC_DEFERRED_TILE_FIXTURE
    need(name&&std::strstr(name,arms[i]?"HcMixDeferredTile128Kernel":"HcMixDeferredNormKernel"),"Wrong captured symbol");
#else
    need(name&&std::strstr(name,arms[i]?"HcMixDeferredSurfaceKernel":"HcMixDeferredNormKernel"),"Wrong captured symbol");
#endif
    uint32_t grid[]={p.gridDim.x,p.gridDim.y,p.gridDim.z};
    uint32_t block[]={p.blockDim.x,p.blockDim.y,p.blockDim.z};
#if defined(LIE_HC_DEFERRED_TILE_FIXTURE) && LIE_HC_DEFERRED_TILE_FIXTURE
    const unsigned nargs=11;
#else
    const unsigned nargs=arms[i]?7:11;
#endif
    need(lie_hds_graph_node(bindings[i],arms[i],
        const_cast<const void*const*>(p.kernelParams),nargs,grid,block,p.sharedMemBytes),"Captured ABI differs");
    const auto& b=*bindings[i];
#if defined(LIE_HC_DEFERRED_TILE_FIXTURE) && LIE_HC_DEFERRED_TILE_FIXTURE
    std::printf("{\"graph\":%u,\"node\":%u,\"arm\":%u,\"symbol\":\"%s\",\"grid\":[16,%u,1],\"block\":[512,1,1],\"dynamic_lds\":0,\"spans\":[",
        serial,i,arms[i],name,p.gridDim.y);
#else
    std::printf("{\"graph\":%u,\"node\":%u,\"arm\":%u,\"symbol\":\"%s\",\"grid\":[16,40,1],\"block\":[512,1,1],\"dynamic_lds\":0,\"spans\":[",
        serial,i,arms[i],name);
#endif
    for(unsigned j=0;j<7;++j)std::printf("%s%llu",j?",":"",(unsigned long long)(uintptr_t)b.span[j].data);
    std::printf("],\"arguments\":[");
    for(unsigned a=0;a<nargs;++a) {
      uintptr_t value=0;std::memcpy(&value,p.kernelParams[a],sizeof(value));
      std::printf("%s%llu",a?",":"",(unsigned long long)value);
    }
    std::puts("]}");
    size_t count=0;hip(hipGraphNodeGetDependentNodes(node,nullptr,&count));
    need(count==(i+1==n?0u:1u),"Graph chain fanout differs");
    if(count) {
      hipGraphNode_t next{};hip(hipGraphNodeGetDependentNodes(node,&next,&count));
      std::printf("{\"graph_edge\":%u,\"from\":%u,\"to\":%u}\n",serial,i,i+1);
      node=next;
    }
  }
  std::fflush(stdout);return unsigned(n);
}

static unsigned bad_bindings(Case& c,Device& d) {
  unsigned count=0;
  const auto reject=[&](lie_qwen_hmp_binding b) {
    need(!lie_qualify_hc_deferred_surface(&b,true,d.stream),"Invalid private binding admitted");++count;
  };
  for(unsigned rows:{0u,2047u,2049u}) {auto b=c.b[1];b.rows=rows;reject(b);}
  auto b=c.b[1];b.deferred=false;reject(b);
  b=c.b[1];b.q8=true;reject(b);
  for(unsigned i=0;i<7;++i) {b=c.b[1];b.span[i].data=nullptr;reject(b);}
  b=c.b[1];--b.span[0].bytes;reject(b);
  b=c.b[1];b.span[2].data=reinterpret_cast<void*>((uintptr_t)b.span[2].data+1u);reject(b);
  b=c.b[1];b.span[5].data=b.span[2].data;reject(b);
  b=c.b[1];b.span[0].data=reinterpret_cast<void*>(UINTPTR_MAX&~uintptr_t(15));reject(b);
  b=c.b[1];--b.span[5].bytes;reject(b);
  b=c.b[1];--b.span[6].bytes;reject(b);
  c.collect();
  for(unsigned arm=0;arm<2;++arm) {
    need(same(c.mixed[arm],blank<float>(c.mixed[arm].size())),"Refusal changed F32 output");
    need(same(c.half[arm],blank<uint16_t>(c.half[arm].size())),"Refusal changed F16 output");
    need(same(c.q8[arm],blank<uint8_t>(c.q8[arm].size())),"Refusal changed unused output");
  }
  need(count==18,"Refusal inventory differs");return count;
}

int main(int argc,char** argv) {
  if(argc==2&&!std::strcmp(argv[1],"--build-info")) {
#if defined(LIE_HC_DEFERRED_TILE_FIXTURE) && LIE_HC_DEFERRED_TILE_FIXTURE
    std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"hc-deferred-tile128\",\"rows\":2048,\"warmup_graphs_per_arm\":8,\"timed_graphs_per_arm\":32,\"banks\":3,\"performance_assessed\":false}");return 0;
#else
    std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"hc-deferred-surface\",\"rows\":2048,\"warmup_graphs_per_arm\":8,\"timed_graphs_per_arm\":32,\"banks\":3,\"performance_assessed\":false}");return 0;
#endif
  }
  if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
  int fd=open(argv[2],O_CREAT|O_EXCL|O_WRONLY,0600);if(fd<0)return 2;
  gzFile archive=gzdopen(fd,"wb1");if(!archive){close(fd);return 2;}
  unsigned cases=0,replays=0,bindings=0,refusals=0,timed=0;bool complete=false,retired=true;
  try {
    hipDeviceProp_t prop{};hip(hipGetDeviceProperties(&prop,0));
    need(!std::strncmp(prop.gcnArchName,"gfx1151",7)&&prop.warpSize==32,"Unexpected GPU");
#if defined(LIE_HC_DEFERRED_TILE_FIXTURE) && LIE_HC_DEFERRED_TILE_FIXTURE
    write(archive,"LIEHDT01",8);
#else
    write(archive,"LIEHDS01",8);
#endif
    for(unsigned pattern=0;pattern<4;++pattern) {
      Device d;hip(hipStreamCreateWithFlags(&d.stream,hipStreamNonBlocking));
      Case c(d,2048,1,pattern,cases++);
      if(!pattern)refusals=bad_bindings(c,d);
      poison_publications(c,0);poison_publications(c,1);
      c.launch(d,0);c.launch(d,1);hip(hipStreamSynchronize(d.stream));
      c.retain(archive);c.immutable();retired=d.close()&&retired;
    }
    {
      Device d;hip(hipStreamCreateWithFlags(&d.stream,hipStreamNonBlocking));
      Case c(d,2048,1,0,cases);
      poison_publications(c,0);poison_publications(c,1);
      c.launch(d,0);c.launch(d,1);hip(hipStreamSynchronize(d.stream));c.equal();
      auto previous=c.mixed[0];
      hipGraph_t g;hip(hipStreamBeginCapture(d.stream,hipStreamCaptureModeThreadLocal));
      c.launch(d,0);c.launch(d,1);hip(hipStreamEndCapture(d.stream,&g));d.graphs.push_back(g);
      bindings+=checked_graph(g,0,{&c.b[0],&c.b[1]},{0,1},d.stream);
      hipGraphExec_t exec;hip(hipGraphInstantiate(&exec,g,nullptr,nullptr,0));d.execs.push_back(exec);
      for(unsigned replay=0;replay<3;++replay) {
        for(size_t i=G;i<c.norm.size()-G;++i)c.norm[i]=replay==2?0.f:c.norm[i]*-.9375f;
        if(replay==1) {
          for(size_t i=G;i<c.scales.size()-G;++i)c.scales[i]*=.8125f;
          for(size_t i=G;i<c.low.size()-G;++i)c.low[i]^=0x8000;
        }
        put(c.dn,c.norm);put(c.ds,c.scales);put(c.dl,c.low);
        poison_publications(c,0);poison_publications(c,1);
        hip(hipGraphLaunch(exec,d.stream));hip(hipStreamSynchronize(d.stream));
        c.id=cases++;c.retain(archive);c.immutable();
        need(!same(c.mixed[0],previous),"Changed graph input retained stale output");
        previous=c.mixed[0];
        if(replay==2)for(size_t i=G;i<c.mixed[0].size()-G;++i)need(c.mixed[0][i]==0.f,"Zero graph output differs");
        ++replays;
      }
      retired=d.close()&&retired;
    }
    {
      Device d;hip(hipStreamCreateWithFlags(&d.stream,hipStreamNonBlocking));
      std::array<std::unique_ptr<Case>,3> banks;
      std::array<std::vector<float>,3> rf;
      std::array<std::vector<uint16_t>,3> rh;
      std::array<std::vector<uint8_t>,3> rq;
      for(unsigned bank=0;bank<3;++bank) {
        banks[bank]=std::make_unique<Case>(d,2048,1,0,cases++);
        auto& c=*banks[bank];poison_publications(c,0);poison_publications(c,1);
        c.launch(d,0);c.launch(d,1);
        hip(hipStreamSynchronize(d.stream));c.retain(archive);
        rf[bank]=c.mixed[0];rh[bank]=c.half[0];rq[bank]=c.q8[0];
      }
      need(!same(rf[0],rf[1])&&!same(rf[0],rf[2])&&!same(rf[1],rf[2]),"Timing banks are not distinct");
      std::array<hipGraphExec_t,2> chains;
      for(unsigned arm=0;arm<2;++arm) {
        hipGraph_t g;hip(hipStreamBeginCapture(d.stream,hipStreamCaptureModeThreadLocal));
        for(auto& c:banks)c->launch(d,arm);
        hip(hipStreamEndCapture(d.stream,&g));d.graphs.push_back(g);
        bindings+=checked_graph(g,arm+1,{&banks[0]->b[arm],&banks[1]->b[arm],&banks[2]->b[arm]},
            {arm,arm,arm},d.stream);
        hipGraphExec_t e;hip(hipGraphInstantiate(&e,g,nullptr,nullptr,0));d.execs.push_back(e);chains[arm]=e;
      }
      hipEvent_t begin,end;hip(hipEventCreate(&begin));hip(hipEventCreate(&end));d.events={begin,end};
      for(unsigned round=0;round<8;++round) {
        float ms[2];
        for(unsigned order=0;order<2;++order) {
          const unsigned arm=(round+order)%2;
          for(auto& c:banks)poison_publications(*c,arm);
          for(unsigned warm=0;warm<WarmGraphs;++warm)hip(hipGraphLaunch(chains[arm],d.stream));
          hip(hipEventRecord(begin,d.stream));
          for(unsigned repeat=0;repeat<TimedGraphs;++repeat)hip(hipGraphLaunch(chains[arm],d.stream));
          hip(hipEventRecord(end,d.stream));hip(hipEventSynchronize(end));hip(hipEventElapsedTime(&ms[arm],begin,end));
        }
        for(unsigned bank=0;bank<3;++bank) {
          auto& c=*banks[bank];c.id=cases++;c.retain(archive);
          need(same(c.mixed[0],rf[bank])&&same(c.half[0],rh[bank])&&same(c.q8[0],rq[bank]),"Timed outputs differ from saved baseline");
          timed+=2;
        }
        std::printf("{\"timing_round\":%u,\"mode\":1,\"first\":%u,\"warmup\":%s,\"calls\":96,\"conditioning_calls\":24,\"parent_ms\":%.9g,\"candidate_ms\":%.9g,\"complete_arrays_equal\":true}\n",
            round,round%2,round<2?"true":"false",ms[0],ms[1]);std::fflush(stdout);
      }
      for(auto& c:banks)c->immutable();retired=d.close()&&retired;
    }
    complete=true;
  }catch(const std::exception& e){std::fprintf(stderr,"HC deferred-surface qualification: %s\n",e.what());}
  const bool closed=gzclose(archive)==Z_OK;
  std::printf("{\"complete\":%s,\"cases\":%u,\"graph_replays\":%u,\"graph_kernel_bindings\":%u,\"timed_complete_arrays\":%u,\"refusals\":%u,\"retired\":%s,\"archive_closed\":%s,\"model_inference\":false}\n",
      complete?"true":"false",cases,replays,bindings,timed,refusals,retired?"true":"false",closed?"true":"false");
  return complete&&cases==34&&replays==3&&bindings==8&&timed==48&&refusals==18&&retired&&closed?0:1;
}
