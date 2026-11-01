// SPDX-License-Identifier: MIT
// Synthetic original-F16 HC-down operator; no model inference or PP/TG claim.
#include "lie/hip_qwen_small.h"
#include "lie/qwen_hc_down_rowpair.h"
#include "q8-qualification-common.hpp"
#include <array>
#include <climits>
#include <cstdio>
#include <fcntl.h>
#include <string>
#include <unistd.h>
#include <zlib.h>

#ifndef LIE_HCD_ROWPAIR_NATIVE_SYMBOL
#error "The audited native and candidate symbols are required"
#endif
static constexpr unsigned M=320,K=10240,Banks=16,Guard=128,Count=M+2*Guard;
static constexpr const char* Names[]={LIE_HCD_ROWPAIR_NATIVE_SYMBOL,LIE_HCD_ROWPAIR_CANDIDATE_SYMBOL};
static constexpr auto WCount=std::size_t(M)*K+2*Guard;
using IO=lie_qwen_hc_down_rowpair_binding;
static constexpr lie_qwen_dense_request Request{LIE_GGUF_F16,K,M,1,false,0};

static IO binding(const uint16_t* w,const float* x,float* y) {
  return {w,x,y,std::size_t(M)*K*2,K*4,M*4};
}
static void run(const IO& io,unsigned arm,hipStream_t stream) {
  require(arm<2,"Invalid arm");
  const int rc=arm?lie_hip_qwen_hc_down_rowpair(&io,&Request,true,stream):
      (lie_hip_qwen_small_gemm(io.weights,LIE_GGUF_F16,io.input,io.output,1,M,K,stream)?0:-1);
  require(rc==0,"HC-down enqueue refused");
  check(hipGetLastError());
}
static void bytes(gzFile archive,const void* data,std::size_t size) {
  require(size<UINT_MAX&&gzwrite(archive,data,unsigned(size))==int(size),"Archive write failed");
}
static void record(gzFile archive,unsigned id,unsigned kind,unsigned ref,unsigned pattern,unsigned origin,
    const std::vector<uint16_t>& w,const std::vector<float>& x,
    const std::vector<float>& a,const std::vector<float>& b) {
  const uint64_t header[]={id,kind,ref,pattern,origin,w.size(),x.size(),a.size()};
  bytes(archive,header,sizeof header);
  if(!w.empty())bytes(archive,w.data(),w.size()*2);
  if(!x.empty())bytes(archive,x.data(),x.size()*4);
  bytes(archive,a.data(),a.size()*4);bytes(archive,b.data(),b.size()*4);
}
static void graph_check(hipGraph_t graph,hipStream_t stream,const char* label,
    const std::vector<IO>& banks,int timing_arm=-1) {
  const unsigned count=banks.size();require(timing_arm<0?count==2:(count==Banks&&timing_arm<2),"Graph scope differs");
  std::size_t n=0;check(hipGraphGetNodes(graph,nullptr,&n));require(n==count,"Wrong graph node count");
  std::vector<hipGraphNode_t> nodes(n);check(hipGraphGetNodes(graph,nodes.data(),&n));
  std::vector<unsigned> ids(n);unsigned seen=0;
  for(unsigned bank=0;bank<count;++bank) {
    const auto& b=banks[bank];lie_qwen_hc_down_rowpair_plan p{};
    require(lie_qwen_hc_down_rowpair_bind(&b,&Request,true,&p),"Graph loan refused");
    std::printf("{\"graph_bank\":\"%s\",\"bank\":%u,\"weights\":%llu,\"input\":%llu,\"output\":%llu,\"weight_bytes\":%zu,\"input_bytes\":%zu,\"output_bytes\":%zu}\n",
        label,bank,(unsigned long long)(uintptr_t)b.weights,(unsigned long long)(uintptr_t)b.input,
        (unsigned long long)(uintptr_t)b.output,b.weight_bytes,b.input_bytes,b.output_bytes);
  }
  for(std::size_t i=0;i<n;++i) {
    hipGraphNodeType type{};check(hipGraphNodeGetType(nodes[i],&type));require(type==hipGraphNodeTypeKernel,"Non-kernel graph node");
    hipKernelNodeParams p{};check(hipGraphKernelNodeGetParams(nodes[i],&p));
    const char* name=hipKernelNameRefByPtr(p.func,stream);require(name&&p.kernelParams,"Missing graph kernel/arguments");
    require((p.gridDim.x==M||p.gridDim.x==M/2)&&p.gridDim.y==1&&p.gridDim.z==1&&p.blockDim.x==512&&p.blockDim.y==1&&p.blockDim.z==1&&!p.sharedMemBytes,"Wrong graph geometry");
    bool matched=false;
    for(unsigned bank=0;bank<count;++bank) {
      const unsigned arm=timing_arm<0?bank:unsigned(timing_arm);const auto& b=banks[bank];
      if((seen&(1u<<bank))||std::strcmp(name,Names[arm]))continue;
      std::array<uint64_t,3> got{};
      const unsigned argc=3;
      for(unsigned j=0;j<argc;++j){require(p.kernelParams[j],"Null graph argument slot");std::memcpy(&got[j],p.kernelParams[j],8);}
      const std::array<uint64_t,3> want{(uintptr_t)b.weights,(uintptr_t)b.input,(uintptr_t)b.output};
      require(p.gridDim.x==(arm?M/2:M),"Wrong arm graph grid");
      if(got!=want)continue;
      ids[i]=bank;seen|=1u<<bank;matched=true;
      std::printf("{\"graph_node\":\"%s\",\"bank\":%u,\"arm\":%u,\"symbol\":\"%s\",\"grid\":[%u,1,1],\"block\":[512,1,1],\"dynamic_lds\":0,\"arguments\":[",label,bank,arm,name,p.gridDim.x);
      for(unsigned j=0;j<argc;++j)std::printf("%s%llu",j?",":"",(unsigned long long)got[j]);
      std::puts("]}");break;
    }
    require(matched,"Wrong graph function/arguments/bank");
  }
  require(seen==(1u<<count)-1,"Missing graph bank");
  std::size_t ec=0;check(hipGraphGetEdges(graph,nullptr,nullptr,&ec));require(ec==count-1,"Wrong graph edge count");
  std::vector<hipGraphNode_t> from(ec),to(ec);check(hipGraphGetEdges(graph,from.data(),to.data(),&ec));unsigned edges=0;
  for(std::size_t i=0;i<ec;++i){auto a=std::find(nodes.begin(),nodes.end(),from[i]),b=std::find(nodes.begin(),nodes.end(),to[i]);
    require(a!=nodes.end()&&b!=nodes.end(),"Unknown graph edge");unsigned x=ids[a-nodes.begin()],y=ids[b-nodes.begin()];
    require(y==x+1&&!(edges&(1u<<x)),"Wrong graph dependency");edges|=1u<<x;
    std::printf("{\"graph_edge\":\"%s\",\"from\":%u,\"to\":%u}\n",label,x,y);}
  require(edges==(1u<<(count-1))-1,"Missing graph dependency");
}

static uint64_t f16_oracle(const std::vector<uint16_t>& weights,const std::vector<float>& input,
    const std::vector<float>& output,unsigned rows,unsigned m,unsigned k,std::size_t origin,double& maximum) {
  require(rows==1&&m==M&&k==K,"Oracle geometry");uint64_t bad=0;
  for(unsigned row:{0u,1u,M/2,M-1}){double sum=0,magnitude=0;
    for(unsigned j=0;j<K;++j){const double product=half(weights[origin+std::size_t(row)*K+j])*double(input[origin+j]);sum+=product;magnitude+=std::abs(product);}
    const double error=std::abs(double(output[origin+row])-sum);maximum=std::max(maximum,error);
    bad+=!std::isfinite(error)||error>magnitude*1e-5+1e-9;}
  return bad;
}

int main(int argc,char** argv) {
  if(argc==2&&!std::strcmp(argv[1],"--build-info")) {
    std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"hc-down-rowpair\",\"m\":320,\"k\":10240,\"rows\":1,\"threads\":512,\"conditioning_replays\":128,\"timing_banks\":16}");return 0;
  }
  if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
  const int fd=open(argv[2],O_CREAT|O_EXCL|O_WRONLY,0600);if(fd<0)return 2;
  gzFile archive=gzdopen(fd,"wb1");if(!archive){close(fd);return 2;}
  Owned own;unsigned records=0,cases=0,graphs=0,timed=0,refusals=0;bool complete=false;
  try {
    hipDeviceProp_t device{};check(hipGetDeviceProperties(&device,0));
    require(!std::strncmp(device.gcnArchName,"gfx1151",7)&&device.warpSize==32,"Unexpected target");
    bytes(archive,"LIEHCDRP",8);check(hipStreamCreateWithFlags(&own.stream,hipStreamNonBlocking));
    auto* w=own.take<uint16_t>(WCount);auto* x=own.take<float>(K+2*Guard);
    auto* a=own.take<float>(Count);auto* b=own.take<float>(Count);
    std::vector<uint16_t> hw(WCount);std::vector<float> hx(K+2*Guard);
    std::vector<float> blank(Count);unsigned origin=Guard;
    auto reset=[&](unsigned g){origin=g;std::fill(blank.begin(),blank.end(),-83.125f);
      std::fill(blank.begin()+g,blank.begin()+g+M,std::bit_cast<float>(0x7fc0a5a5u));};
    auto prepare=[&](unsigned pattern,unsigned salt=0){uint32_t seed=0x2812c7a5u+pattern+salt*317;
      for(std::size_t i=0;i<hw.size();++i){const auto q=rng(seed);uint16_t v=uint16_t(((9+q%11)<<10)|(q&1023)|((q&1)?0x8000:0));
        if(pattern==1)v=uint16_t(0x7bff|(i%2?0x8000:0));
        if(pattern==2&&i%5)v=0;
        if(pattern==3)v=uint16_t((1+q%1023)|((q&1)?0x8000:0));
        if(pattern==4)v=0;
        hw[i]=v;}
      for(std::size_t i=0;i<hx.size();++i){auto q=rng(seed);float v=float(int(q%2047)-1023)/256.0f;
        if(pattern==1)v=i%2?-1024.0f:1024.0f;
        if(pattern==2)v=i%2?-1.0f:1.0f;
        if(pattern==3)v=float(int(q%255)-127)/64.0f;
        hx[i]=v;}
      put(w,hw);put(x,hx);
    };
    auto launch=[&](){run(binding(w+origin,x+origin,a+origin),0,own.stream);run(binding(w+origin,x+origin,b+origin),1,own.stream);};
    auto verify=[&](unsigned pattern,bool graph){auto av=get(a,Count),bv=get(b,Count);bool guards=true;
      for(unsigned i=0;i<Count;++i)if(i<origin||i>=origin+M)guards&=std::bit_cast<uint32_t>(av[i])==std::bit_cast<uint32_t>(blank[i]);
        else require(std::isfinite(av[i])&&std::isfinite(bv[i]),"Nonfinite output");
      double maximum=0;auto bad=f16_oracle(hw,hx,bv,1,M,K,origin,maximum);
      require(!diff(av,bv)&&guards&&!bad&&unchanged(w,hw)&&unchanged(x,hx),"Full output/oracle/guard/immutable mismatch");
      record(archive,records++,0,0,pattern,origin,hw,hx,av,bv);
      std::printf("{\"case\":%u,\"origin\":%u,\"pattern\":%u,\"changed_graph\":%s,\"fp64_max_abs\":%.9g}\n",cases++,origin,pattern,graph?"true":"false",maximum);
    };
    for(unsigned g:{1u,16u,128u})for(unsigned pattern=0;pattern<5;++pattern){reset(g);prepare(pattern);
      put(a,blank);put(b,blank);launch();check(hipStreamSynchronize(own.stream));verify(pattern,false);}
    reset(Guard);prepare(0);
    hipGraph_t changed=nullptr;check(hipStreamBeginCapture(own.stream,hipStreamCaptureModeThreadLocal));launch();
    check(hipStreamEndCapture(own.stream,&changed));own.graphs.push_back(changed);
    graph_check(changed,own.stream,"changed",{binding(w+Guard,x+Guard,a+Guard),binding(w+Guard,x+Guard,b+Guard)});
    hipGraphExec_t changed_exec=nullptr;check(hipGraphInstantiate(&changed_exec,changed,nullptr,nullptr,0));own.execs.push_back(changed_exec);
    for(unsigned replay=0;replay<3;++replay){for(auto& v:hx)v=v*0.5f+float(replay+1)*0.125f;put(x,hx);
      put(a,blank);put(b,blank);check(hipGraphLaunch(changed_exec,own.stream));check(hipStreamSynchronize(own.stream));verify(5+replay,true);++graphs;}
    std::array<uint16_t*,Banks> bw;std::array<float*,Banks> bx;std::array<float*,Banks> ba,bb;
    std::array<std::vector<uint16_t>,Banks> sw;std::array<std::vector<float>,Banks> sx;
    std::array<std::vector<float>,Banks> reference;std::array<unsigned,Banks> refids;
    for(unsigned bank=0;bank<Banks;++bank){prepare(0,bank+23);sw[bank]=hw;sx[bank]=hx;
      bw[bank]=own.take<uint16_t>(WCount);bx[bank]=own.take<float>(hx.size());ba[bank]=own.take<float>(Count);bb[bank]=own.take<float>(Count);
      put(bw[bank],hw);put(bx[bank],hx);put(ba[bank],blank);put(bb[bank],blank);
      run(binding(bw[bank]+Guard,bx[bank]+Guard,ba[bank]+Guard),0,own.stream);run(binding(bw[bank]+Guard,bx[bank]+Guard,bb[bank]+Guard),1,own.stream);
      check(hipStreamSynchronize(own.stream));reference[bank]=get(ba[bank],Count);auto bv=get(bb[bank],Count);double maximum=0;
      for(unsigned i=0;i<Count;++i)
        require(i>=Guard&&i<Guard+M?std::isfinite(reference[bank][i]):
            std::bit_cast<uint32_t>(reference[bank][i])==std::bit_cast<uint32_t>(blank[i]),"Timing reference finite/guard failure");
      require(!diff(reference[bank],bv)&&!f16_oracle(hw,hx,bv,1,M,K,Guard,maximum),"Timing reference invalid");refids[bank]=records;
      record(archive,records++,1,bank,0,Guard,hw,hx,reference[bank],bv);
    }
    std::array<hipGraphExec_t,2> chain;
    for(unsigned arm=0;arm<2;++arm){std::vector<IO> banks;for(unsigned bank=0;bank<Banks;++bank)banks.push_back(binding(bw[bank]+Guard,bx[bank]+Guard,(arm?bb[bank]:ba[bank])+Guard));
      hipGraph_t g=nullptr;check(hipStreamBeginCapture(own.stream,hipStreamCaptureModeThreadLocal));for(const auto& io:banks)run(io,arm,own.stream);
      check(hipStreamEndCapture(own.stream,&g));own.graphs.push_back(g);const std::string label="timing-"+std::to_string(arm);
      graph_check(g,own.stream,label.c_str(),banks,int(arm));hipGraphExec_t exec=nullptr;check(hipGraphInstantiate(&exec,g,nullptr,nullptr,0));own.execs.push_back(exec);chain[arm]=exec;
    }
    hipEvent_t begin=nullptr,end=nullptr;check(hipEventCreate(&begin));check(hipEventCreate(&end));own.events.push_back(begin);own.events.push_back(end);
    for(unsigned round=0;round<8;++round){float ms[2]{};
      for(unsigned order=0;order<2;++order){const unsigned arm=(round+order)%2;
        for(unsigned repeat=0;repeat<128;++repeat)check(hipGraphLaunch(chain[arm],own.stream));check(hipStreamSynchronize(own.stream));
        check(hipEventRecord(begin,own.stream));for(unsigned repeat=0;repeat<12;++repeat)check(hipGraphLaunch(chain[arm],own.stream));
        check(hipEventRecord(end,own.stream));check(hipEventSynchronize(end));check(hipEventElapsedTime(&ms[arm],begin,end));}
      for(unsigned bank=0;bank<Banks;++bank){auto av=get(ba[bank],Count),bv=get(bb[bank],Count);
        require(!diff(reference[bank],av)&&!diff(reference[bank],bv),"Timed full output differs");
        record(archive,records++,2,refids[bank],0,Guard,{},{},av,bv);timed+=2;}
      std::printf("{\"timing_round\":%u,\"warmup\":%s,\"first\":%u,\"calls\":192,\"conditioning_replays\":128,\"native_ms\":%.9g,\"candidate_ms\":%.9g}\n",round,round<2?"true":"false",round%2,ms[0],ms[1]);
    }
    for(unsigned bank=0;bank<Banks;++bank)require(unchanged(bw[bank],sw[bank])&&unchanged(bx[bank],sx[bank]),"Timed immutable operand changed");
    const IO valid=binding(w+Guard,x+Guard,b+Guard);put(b,blank);
    for(unsigned defect=0;defect<22;++defect){auto io=valid;auto request=Request;const auto* rp=&request;bool ordinary=true;
      switch(defect){case 0:io.weights=nullptr;break;case 1:io.input=nullptr;break;case 2:io.output=nullptr;break;case 3:rp=nullptr;break;
        case 4:io.weights=static_cast<const char*>(io.weights)+1;break;case 5:io.input=reinterpret_cast<const float*>(reinterpret_cast<const char*>(io.input)+2);break;
        case 6:io.output=reinterpret_cast<float*>(reinterpret_cast<char*>(io.output)+1);break;case 7:--io.weight_bytes;break;case 8:--io.input_bytes;break;
        case 9:--io.output_bytes;break;case 10:io.output=const_cast<float*>(static_cast<const float*>(io.weights));break;case 11:io.output=const_cast<float*>(static_cast<const float*>(io.input));break;
        case 12:request.prefill=true;break;case 13:request.rows=0;break;case 14:request.rows=2;break;case 15:request.m=0;break;case 16:request.m=1;break;
        case 17:request.m=319;break;case 18:request.m=321;break;case 19:request.k=10239;break;case 20:request.storage_type=LIE_GGUF_Q8_0;break;case 21:ordinary=false;break;}
      require(lie_hip_qwen_hc_down_rowpair(&io,rp,ordinary,own.stream)==-1,"Invalid binding admitted");++refusals;
    }
    check(hipStreamSynchronize(own.stream));require(unchanged(b,blank),"Rejected binding wrote output");complete=true;
  }catch(const std::exception& error){std::fprintf(stderr,"HC-down rowpair: %s\n",error.what());}
  const bool retired=own.close(),closed=gzclose(archive)==Z_OK;
  std::printf("{\"complete\":%s,\"cases\":%u,\"records\":%u,\"graph_replays\":%u,\"refusals\":%u,\"timed_complete_arrays\":%u,\"closed\":%s,\"archive_closed\":%s,\"model_inference\":false}\n",
      complete?"true":"false",cases,records,graphs,refusals,timed,retired?"true":"false",closed?"true":"false");
  return complete&&cases==18&&records==162&&graphs==3&&refusals==22&&timed==256&&retired&&closed?0:1;
}
