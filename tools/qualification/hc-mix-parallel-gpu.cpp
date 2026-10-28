// SPDX-License-Identifier: MIT
// Shared retained HC helpers; original legacy main remains unchanged.
#include "hc-mix-fixture.hpp"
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
