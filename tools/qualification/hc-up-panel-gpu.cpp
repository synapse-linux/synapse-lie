// SPDX-License-Identifier: MIT
// Synthetic original-F16 delivery qualification; shared retained array/oracle
// helpers, no CPU or GPU model forward. Build-info never initializes HIP.
#include <hip/hip_runtime.h>
#include "hc-up-panel-probe.h"
#include "hc-mix-fixture.hpp"
#include "capture-loaded-hip-code.hpp"
#include <cstdlib>

static std::vector<uint16_t> packed_oracle(const std::vector<uint16_t>& up,size_t guard=G) {
  auto result=blank<uint16_t>(up.size());
  for(size_t s=0;s<4;++s)for(size_t h=0;h<H;++h)for(size_t k=0;k<K;++k) {
    const size_t row=h*4+s;
    const size_t dst=(((row/256)*10+k/32)*256+row%256)*32+k%32;
    result[guard+dst]=up[guard+(s*H+h)*K+k];
  }
  return result;
}
struct PanelCase:Case {
  uint16_t *dp;
  std::vector<uint16_t> packed;
  std::vector<float> inject_w;
  float *diw=nullptr;
  std::array<float*,2> di{};
  std::array<std::vector<float>,2> injected;
  std::array<lie_hcp_binding,2> panel{};
  lie_hcp_pack pack_binding{};
  bool injection;
  PanelCase(Device& d,unsigned rows,unsigned kind,bool inj,unsigned p,unsigned serial):
      Case(d,rows,kind==LIE_HCP_DEFERRED?1:0,p,serial),injection(inj) {
    packed=blank<uint16_t>(up.size());dp=d.take<uint16_t>(packed.size());put(dp,packed);
    pack_binding={{du+G,D*K*2},{dp+G,D*K*2}};
    if(injection) {
      inject_w=blank<float>(4*D+2*G);uint32_t seed=193u+serial*163u;
      for(size_t j=G;j<inject_w.size()-G;++j)inject_w[j]=float(int(rng(seed)%8193)-4096)/65536.f;
      diw=d.take<float>(inject_w.size());put(diw,inject_w);
    }
    for(unsigned v=0;v<2;++v) {
      auto& target=panel[v];target.rows=n;target.kind=kind;target.inject=inj;
      const unsigned old[]={LIE_QWEN_HMP_UP,LIE_QWEN_HMP_LOW,LIE_QWEN_HMP_NORM,
        LIE_QWEN_HMP_SCALES,LIE_QWEN_HMP_GAMMA,LIE_QWEN_HMP_MIX,LIE_QWEN_HMP_HALF};
      const unsigned slots[]={LIE_HCP_ORIGINAL,LIE_HCP_LOW,LIE_HCP_RES,LIE_HCP_SCALES,
        LIE_HCP_GAMMA,LIE_HCP_MIX,LIE_HCP_HALF};
      for(unsigned j=0;j<7;++j)target.span[slots[j]]={b[v].span[old[j]].data,b[v].span[old[j]].bytes};
      target.span[LIE_HCP_PACKED]=pack_binding.packed;
      if(kind==LIE_HCP_VIEW)target.span[LIE_HCP_Q8]={b[v].span[LIE_QWEN_HMP_Q8].data,b[v].span[LIE_QWEN_HMP_Q8].bytes};
      if(injection) {
        injected[v]=blank<float>(n*12+2*G);di[v]=d.take<float>(injected[v].size());put(di[v],injected[v]);
        target.span[LIE_HCP_INJECT_W]={diw+G,4*D*4};
        target.span[LIE_HCP_INJECT]={di[v]+G,n*12*4};
      }
      need(lie_hcp_valid(&target),"Private panel binding refused");
    }
    prepare(d);hip(hipStreamSynchronize(d.stream));immutable_panel();
  }
  void prepare(Device& d) {need(lie_qualify_hcp_pack(&pack_binding,d.stream),"Panel pack refused");}
  void launch(Device& d,unsigned arm) {need(lie_qualify_hcp_submit(&panel[arm],arm,d.stream),"Panel consumer refused");}
  void equal_panel() {
    equal();
    if(injection) {
      for(unsigned v=0;v<2;++v)injected[v]=get(di[v],injected[v].size());
      need(same(injected[0],injected[1]),"Full optional injection arrays differ");
      for(size_t i=0;i<G;++i)need(std::bit_cast<uint32_t>(injected[0][i])==0xa5a5a5a5u &&
          std::bit_cast<uint32_t>(injected[0][injected[0].size()-1-i])==0xa5a5a5a5u,"Inject guard changed");
      for(size_t i=G;i<injected[0].size()-G;++i)need(std::isfinite(injected[0][i]),"Nonfinite injection");
    }
  }
  void immutable_panel() {
    immutable();packed=get(dp,packed.size());
    need(same(packed,packed_oracle(up)),"Full packed payload/guard differs from independent permutation");
    if(injection)need(same(get(diw,inject_w.size()),inject_w),"Injection weights changed");
  }
  void retain_panel(gzFile archive) {
    equal_panel();immutable_panel();
    uint64_t extra[]={injection?1u:0u,injected[0].size(),up.size()};write(archive,extra,sizeof(extra));
    retain(archive);
    if(injection)for(unsigned v=0;v<2;++v)write(archive,injected[v].data(),injected[v].size()*4);
    write(archive,up.data(),up.size()*2);write(archive,packed.data(),packed.size()*2);
  }
};

template<class T>static T graph_arg(const hipKernelNodeParams& p,unsigned index) {
  need(p.kernelParams&&p.kernelParams[index],"Missing captured kernel argument");
  T value;std::memcpy(&value,p.kernelParams[index],sizeof(value));return value;
}
static void graph_check(hipGraph_t graph,const PanelCase& c,bool pack_first,
                         const std::vector<unsigned>& arms,unsigned serial) {
  size_t count=0,roots=0,edges=0;hip(hipGraphGetNodes(graph,nullptr,&count));
  hip(hipGraphGetRootNodes(graph,nullptr,&roots));hip(hipGraphGetEdges(graph,nullptr,nullptr,&edges));
  const size_t expected=(pack_first?1:0)+arms.size()*(c.injection?2:1);
  need(count==expected&&roots==1&&edges+1==count,"Graph extent/dependencies differ");
  hipGraphNode_t node;hip(hipGraphGetRootNodes(graph,&node,&roots));
  size_t ix=0;
  const auto next=[&]() {
    size_t n=0;hip(hipGraphNodeGetDependentNodes(node,nullptr,&n));
    need(n==(ix+1<count?1u:0u),"Graph dependency chain differs");
    if(n){hipGraphNode_t successor;hip(hipGraphNodeGetDependentNodes(node,&successor,&n));node=successor;}++ix;
  };
  const auto parameters=[&]() {
    hipGraphNodeType type;hip(hipGraphNodeGetType(node,&type));need(type==hipGraphNodeTypeKernel,"Non-kernel graph node");
    hipKernelNodeParams p{};hip(hipGraphKernelNodeGetParams(node,&p));
    need(p.blockDim.y==1&&p.blockDim.z==1&&p.gridDim.z==1&&!p.sharedMemBytes,"Graph launch shape differs");return p;
  };
  if(pack_first) {
    auto p=parameters();need(p.func==lie_qualify_hcp_pack_function()&&p.blockDim.x==256&&
      p.gridDim.x==1600&&p.gridDim.y==1,"Wrong graph pack function/shape");
    need(graph_arg<void*>(p,0)==c.pack_binding.original.data&&
      graph_arg<void*>(p,1)==c.pack_binding.packed.data,"Wrong graph pack operands");next();
  }
  for(unsigned arm:arms) {
    const auto& b=c.panel[arm];auto p=parameters();
    need(p.func==lie_qualify_hcp_function(b.kind,arm)&&p.blockDim.x==512&&
      p.gridDim.x==(c.n+127)/128&&p.gridDim.y==40,"Wrong graph consumer function/shape");
    need(graph_arg<void*>(p,0)==b.span[arm?LIE_HCP_PACKED:LIE_HCP_ORIGINAL].data&&
      graph_arg<void*>(p,1)==b.span[LIE_HCP_LOW].data&&
      graph_arg<void*>(p,2)==b.span[LIE_HCP_MIX].data&&
      graph_arg<size_t>(p,3)==c.n,"Wrong graph consumer arguments");
    const unsigned res=b.kind==LIE_HCP_DEFERRED?6:4;
    need(graph_arg<void*>(p,res)==b.span[LIE_HCP_RES].data&&
      graph_arg<void*>(p,res+1)==b.span[LIE_HCP_HALF].data,"Wrong graph publications");
    if(b.kind==LIE_HCP_DEFERRED) {
      need(graph_arg<size_t>(p,4)==D&&graph_arg<size_t>(p,5)==K&&
        graph_arg<void*>(p,8)==nullptr&&
        graph_arg<void*>(p,9)==b.span[LIE_HCP_SCALES].data&&
        graph_arg<void*>(p,10)==b.span[LIE_HCP_GAMMA].data,"Wrong deferred dimensions/norm arguments");
    } else need(graph_arg<void*>(p,6)==b.span[LIE_HCP_Q8].data&&
      graph_arg<void*>(p,7)==b.span[LIE_HCP_GAMMA].data&&
      graph_arg<void*>(p,8)==b.span[LIE_HCP_SCALES].data,"Wrong view Q8/norm arguments");
    next();
    if(c.injection) {
      p=parameters();const char* name=hipKernelNameRefByPtr(p.func,nullptr);
      // Pinned to the audited parent metadata: float,false, not another
      // specialization with a similar printable name.
      need(name&&!std::strcmp(name,"_ZN3lie8qwen_hip2hc26HcInjectDeferredNormKernelIfLb0EEEvPKT_PKfS7_PfS8_jS7_S7_")&&
        p.gridDim.x==c.n&&p.gridDim.y==3&&p.blockDim.x==256,"Wrong original inject graph function/shape");
      const void *want[]={b.span[LIE_HCP_RES].data,nullptr,b.span[LIE_HCP_INJECT_W].data,nullptr,b.span[LIE_HCP_INJECT].data};
      for(unsigned j=0;j<5;++j)need(graph_arg<void*>(p,j)==want[j],"Wrong inject argument");
      need(graph_arg<unsigned>(p,5)==H&&
        graph_arg<void*>(p,6)==b.span[LIE_HCP_SCALES].data&&
        graph_arg<void*>(p,7)==b.span[LIE_HCP_GAMMA].data,"Wrong inject normalization arguments");next();
    }
  }
  need(ix==count,"Graph traversal incomplete");
  std::printf("{\"graph\":%u,\"rows\":%u,\"kind\":%u,\"nodes\":%zu,\"pack\":%s,\"injection\":%s,\"exact_functions_arguments_and_edges\":true}\n",
    serial,c.n,c.panel[0].kind,count,pack_first?"true":"false",c.injection?"true":"false");std::fflush(stdout);
}
static hipGraphExec_t captured(Device& d,PanelCase& c,bool prepare,
                               const std::vector<unsigned>& arms,unsigned serial) {
  hipGraph_t graph;hip(hipStreamBeginCapture(d.stream,hipStreamCaptureModeThreadLocal));
  if(prepare)c.prepare(d);for(auto arm:arms)c.launch(d,arm);
  hip(hipStreamEndCapture(d.stream,&graph));d.graphs.push_back(graph);graph_check(graph,c,prepare,arms,serial);
  hipGraphExec_t exec;hip(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));d.execs.push_back(exec);return exec;
}
static float timed(Device& d,hipGraphExec_t exec,unsigned calls) {
  for(unsigned i=0;i<8;++i)hip(hipGraphLaunch(exec,d.stream));
  hipEvent_t start,end;hip(hipEventCreate(&start));hip(hipEventCreate(&end));d.events.push_back(start);d.events.push_back(end);
  hip(hipEventRecord(start,d.stream));for(unsigned i=0;i<calls;++i)hip(hipGraphLaunch(exec,d.stream));
  hip(hipEventRecord(end,d.stream));hip(hipEventSynchronize(end));float ms=0;hip(hipEventElapsedTime(&ms,start,end));need(std::isfinite(ms)&&ms>0,"Invalid device duration");return ms;
}
int main(int argc,char** argv) {
  if(argc==2&&!std::strcmp(argv[1],"--build-info")) {
    std::puts("{\"synthetic\":true,\"target\":\"gfx1151\",\"exactness_class\":\"exact-to-parent\",\"model_inference\":false,\"raw_pack_alignments\":8,\"numerical_records\":35,\"timing_cells\":6,\"measured_pairs_per_cell\":6,\"calls_per_sample\":32,\"prefill_rows\":2048,\"normal_selected\":false}");return 0;
  }
  if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
  int fd=open(argv[2],O_CREAT|O_EXCL|O_WRONLY,0600);if(fd<0)return 2;
  gzFile archive=gzdopen(fd,"wb1");if(!archive){close(fd);return 2;}
  unsigned records=0,graphs=0,replays=0,timing=0;bool retired=true,ok=false;
  try {
    hipDeviceProp_t prop{};hip(hipGetDeviceProperties(&prop,0));
    need(!std::strncmp(prop.gcnArchName,"gfx1151",7)&&prop.warpSize==32,"Unexpected target");
    write(archive,"LIEHCP01",8);
    for(unsigned offset=0;offset<8;++offset) {
      Device d;hip(hipStreamCreateWithFlags(&d.stream,hipStreamNonBlocking));const size_t g=G+offset*8;
      auto source=blank<uint16_t>(D*K+2*g),expected=source;
      for(size_t i=0;i<D*K;++i)source[g+i]=uint16_t((i*40503u)^((i>>16)*7919u)^offset);
      expected=packed_oracle(source,g);auto original=d.take<uint16_t>(source.size()),packed=d.take<uint16_t>(source.size());
      put(original,source);put(packed,blank<uint16_t>(source.size()));
      const lie_hcp_pack b{{original+g,D*K*2},{packed+g,D*K*2}};
      need(lie_qualify_hcp_pack(&b,d.stream),"Raw-bit pack refused");hip(hipStreamSynchronize(d.stream));
      auto actual=get(packed,source.size());need(same(actual,expected)&&same(get(original,source.size()),source),"Raw-bit pack/immutability mismatch");
      const uint64_t header[]={offset,g,source.size()};write(archive,header,sizeof(header));
      write(archive,source.data(),source.size()*2);write(archive,actual.data(),actual.size()*2);
      std::printf("{\"raw_pack\":%u,\"all_65536_patterns\":true,\"coordinates\":3276800,\"source_immutable\":true,\"guards\":true}\n",offset);
      retired=d.close()&&retired;
    }
    for(unsigned kind=0;kind<2;++kind) {
      for(unsigned rows:{96u,127u,128u,129u,2047u,2048u,2049u}) {
        Device d;hip(hipStreamCreateWithFlags(&d.stream,hipStreamNonBlocking));
        PanelCase c(d,rows,kind,kind==LIE_HCP_DEFERRED,0,records++);
        c.launch(d,0);c.launch(d,1);hip(hipStreamSynchronize(d.stream));c.retain_panel(archive);retired=d.close()&&retired;
      }
      for(unsigned pattern=1;pattern<=3;++pattern) {
        Device d;hip(hipStreamCreateWithFlags(&d.stream,hipStreamNonBlocking));
        PanelCase c(d,128,kind,kind==LIE_HCP_DEFERRED,pattern,records++);
        c.launch(d,0);c.launch(d,1);hip(hipStreamSynchronize(d.stream));c.retain_panel(archive);retired=d.close()&&retired;
      }
      {
        Device d;hip(hipStreamCreateWithFlags(&d.stream,hipStreamNonBlocking));
        PanelCase c(d,129,kind,kind==LIE_HCP_DEFERRED,0,records);
        auto exec=captured(d,c,true,{0,1},graphs++);std::vector<float> previous;
        for(unsigned replay=0;replay<3;++replay) {
          for(size_t i=G;i<c.norm.size()-G;++i)c.norm[i]*=-.9375f;
          for(size_t i=G;i<c.low.size()-G;++i)c.low[i]^=0x8000;
          if(replay==1)for(size_t i=G;i<c.up.size()-G;++i)c.up[i]^=0x8000;
          put(c.dn,c.norm);put(c.dl,c.low);put(c.du,c.up);
          hip(hipGraphLaunch(exec,d.stream));hip(hipStreamSynchronize(d.stream));
          c.id=records++;c.retain_panel(archive);need(!same(previous,c.mixed[0]),"Changed-input replay did not change publication");previous=c.mixed[0];++replays;
        }
        retired=d.close()&&retired;
      }
    }
    for(unsigned cell=0;cell<3;++cell) {
      Device d;hip(hipStreamCreateWithFlags(&d.stream,hipStreamNonBlocking));
      std::array<std::unique_ptr<PanelCase>,3> banks;
      std::array<std::array<std::array<hipGraphExec_t,2>,2>,3> execs;
      for(unsigned bank=0;bank<3;++bank) {
        banks[bank]=std::make_unique<PanelCase>(d,2048,cell==2?LIE_HCP_VIEW:LIE_HCP_DEFERRED,cell==1,0,records++);
        auto& c=*banks[bank];c.launch(d,0);c.launch(d,1);hip(hipStreamSynchronize(d.stream));c.retain_panel(archive);
        for(unsigned scope=0;scope<2;++scope)for(unsigned arm=0;arm<2;++arm)
          execs[bank][scope][arm]=captured(d,c,scope&&arm,{arm},graphs++);
      }
      for(unsigned scope=0;scope<2;++scope)for(unsigned round=0;round<8;++round) {
        const unsigned bank=round%3,first=round%2;auto& c=*banks[bank];float ms[2];
        for(unsigned order=0;order<2;++order){const unsigned arm=first^order;ms[arm]=timed(d,execs[bank][scope][arm],32);}
        c.equal_panel();c.immutable_panel();
        std::printf("{\"timing\":%u,\"cell\":%u,\"scope\":%u,\"round\":%u,\"bank\":%u,\"first\":%u,\"warmup\":%s,\"calls\":32,\"native_ms\":%.9g,\"panel_ms\":%.9g,\"full_outputs_equal\":true}\n",
          timing++,cell,scope,round,bank,first,round<2?"true":"false",ms[0],ms[1]);std::fflush(stdout);
      }
      retired=d.close()&&retired;
    }
    need(records==35&&graphs==38&&replays==6&&timing==48&&retired,"Incomplete qualification inventory");
    ok=true;
  } catch(const std::exception& error) {std::fprintf(stderr,"HC panel qualification failed: %s\n",error.what());}
  const bool closed=gzclose(archive)==Z_OK;
  if(ok&&closed) {
    try {
      const char* path=std::getenv("LIE_DIAG_CODEOBJECT_DIRECTORY");need(path&&*path,"Loaded-image directory required");
      lie::qualify::capture_loaded_images(path,lie::qualify::LoadedImageScope::three_arm_carry);
    } catch(const std::exception& error) {std::fprintf(stderr,"HC panel image qualification failed: %s\n",error.what());ok=false;}
  }
  std::printf("{\"complete\":%s,\"records\":%u,\"graphs\":%u,\"replays\":%u,\"timing_pairs\":%u,\"retired\":%s,\"archive_closed\":%s,\"model_inference\":false}\n",
    ok&&closed?"true":"false",records,graphs,replays,timing,retired?"true":"false",closed?"true":"false");
  return ok&&closed?0:1;
}
