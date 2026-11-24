// SPDX-License-Identifier: MIT
// Complete selected two-wave operator versus shared-input output-row pairs.
#include "lie/hip_qwen_vector.h"
#include "q8-k-row-pairs-probe.h"
#ifdef LIE_Q8_SUBWAVE_PAIRS_QUALIFICATION
#include "q8-subwave-pairs-graph.h"
#define LIE_Q8_ONE_ROW_CONDITIONED_QUALIFICATION 1
#ifndef LIE_Q8_SUBWAVE_PAIRS_SYMBOL
#error "The independently audited subwave-pair symbol is required"
#endif
#endif
#if defined(LIE_Q8_COMPACT_SCALES_QUALIFICATION) || defined(LIE_Q8_LOCAL_OWNER_QUALIFICATION) || defined(LIE_Q8_AR_WEIGHT_ADDRESS_QUALIFICATION) || defined(LIE_Q8_PAIRED_TRANSPORT_QUALIFICATION) || defined(LIE_Q8_CU_MODE_QUALIFICATION)
#define LIE_Q8_ONE_ROW_CONDITIONED_QUALIFICATION 1
#include "q8-compact-scales-graph.h"
#endif
#ifdef LIE_Q8_CU_MODE_QUALIFICATION
#include "q8-cu-mode-probe.h"
#ifndef LIE_Q8_CU_MODE_SYMBOL
#error "The independently audited CU-mode symbol is required"
#endif
#endif
#ifdef LIE_Q8_PAIRED_TRANSPORT_QUALIFICATION
#include "q8-k-paired-transport-probe.h"
#ifndef LIE_Q8_PAIRED_TRANSPORT_SYMBOL
#error "The independently audited paired-transport symbol is required"
#endif
#endif
#ifdef LIE_Q8_AR_WEIGHT_ADDRESS_QUALIFICATION
#include "q8-ar-weight-address-probe.h"
#ifndef LIE_Q8_AR_WEIGHT_ADDRESS_SYMBOL
#error "The independently audited weight-address entry symbol is required"
#endif
#endif
#ifdef LIE_Q8_LOCAL_OWNER_QUALIFICATION
#include "q8-local-owner-probe.h"
#ifndef LIE_Q8_LOCAL_OWNER_SYMBOL
#error "The independently audited local-owner entry symbol is required"
#endif
#endif
#ifdef LIE_Q8_COMPACT_SCALES_QUALIFICATION
#ifndef LIE_Q8_COMPACT_SCALES_SYMBOL
#error "The independently audited compact-scale entry symbol is required"
#endif
#endif
#ifdef LIE_Q8_K_PARALLEL_PAIRS_QUALIFICATION
#include "q8-k-parallel-pairs-probe.h"
#ifndef LIE_Q8_K_PARALLEL_PAIR_SYMBOL
#error "The independently audited parallel entry symbol is required"
#endif
#endif
#include "q8-qualification-common.hpp"
#include <array>
#include <string>
#include <zlib.h>
#include <fcntl.h>
#include <unistd.h>
static constexpr unsigned G=16,K=2560,MaxM=16384,Stride=80;
static constexpr const char *Names[]={
 "_ZN3lie8qwen_hip6vectorL28mul_mat_vec_q8_k_cooperativeEPKNS_11hip_formats10block_q8_0EPKNS2_10block_q8_1EPf",
#ifdef LIE_Q8_SUBWAVE_PAIRS_QUALIFICATION
 LIE_Q8_SUBWAVE_PAIRS_SYMBOL};
#elif defined(LIE_Q8_CU_MODE_QUALIFICATION)
 LIE_Q8_CU_MODE_SYMBOL};
#elif defined(LIE_Q8_PAIRED_TRANSPORT_QUALIFICATION)
 LIE_Q8_PAIRED_TRANSPORT_SYMBOL};
#elif defined(LIE_Q8_AR_WEIGHT_ADDRESS_QUALIFICATION)
 LIE_Q8_AR_WEIGHT_ADDRESS_SYMBOL};
#elif defined(LIE_Q8_LOCAL_OWNER_QUALIFICATION)
 LIE_Q8_LOCAL_OWNER_SYMBOL};
#elif defined(LIE_Q8_COMPACT_SCALES_QUALIFICATION)
 LIE_Q8_COMPACT_SCALES_SYMBOL};
#elif defined(LIE_Q8_K_PARALLEL_PAIRS_QUALIFICATION)
 LIE_Q8_K_PARALLEL_PAIR_SYMBOL};
#else
 "_ZN3lie8qwen_hip6vectorL26mul_mat_vec_q8_k_row_pairsEPKNS_11hip_formats10block_q8_0EPKNS2_10block_q8_1EPf"};
#endif
static int candidate_submit(const lie_q8_k_row_pairs_binding *io,
 const lie_qwen_dense_request *r,void *stream) {
#ifdef LIE_Q8_SUBWAVE_PAIRS_QUALIFICATION
 return lie_qualify_q8_subwave_pairs(io,r,true,stream);
#elif defined(LIE_Q8_CU_MODE_QUALIFICATION)
 return lie_qualify_q8_cu_mode(io,r,stream);
#elif defined(LIE_Q8_PAIRED_TRANSPORT_QUALIFICATION)
 return lie_qualify_q8_k_paired_transport(io,r,stream);
#elif defined(LIE_Q8_AR_WEIGHT_ADDRESS_QUALIFICATION)
 return lie_qualify_q8_ar_weight_buffer(io,r,stream);
#elif defined(LIE_Q8_LOCAL_OWNER_QUALIFICATION)
 return lie_qualify_q8_local_owner(io,r,stream);
#elif defined(LIE_Q8_COMPACT_SCALES_QUALIFICATION)
#ifdef LIE_Q8_SCALE_PUBLICATION_QUALIFICATION
 return lie_qualify_q8_scale_publication(io,r,stream);
#else
 return lie_qualify_q8_compact_scales(io,r,stream);
#endif
#elif defined(LIE_Q8_K_PARALLEL_PAIRS_QUALIFICATION)
 return lie_qualify_q8_k_parallel_pairs(io,r,stream);
#else
 return lie_qualify_q8_k_row_pairs(io,r,stream);
#endif
}
static bool candidate_graph_check(const lie_q8_k_row_pairs_binding *io,
 const lie_qwen_dense_request *r,unsigned arm,void *const *args,size_t count,
 const uint32_t grid[3],const uint32_t block[3],size_t lds) {
#ifdef LIE_Q8_SUBWAVE_PAIRS_QUALIFICATION
 return lie_q8_subwave_pairs_graph_node(io,r,arm,args,count,grid,block,lds);
#elif defined(LIE_Q8_ONE_ROW_CONDITIONED_QUALIFICATION)
 return lie_q8_compact_scales_graph_node(io,r,arm,args,count,grid,block,lds);
#elif defined(LIE_Q8_K_PARALLEL_PAIRS_QUALIFICATION)
 return lie_q8_k_parallel_pairs_graph_node(io,r,arm,args,count,grid,block,lds);
#else
 return lie_q8_k_row_pairs_graph_node(io,r,arm,args,count,grid,block,lds);
#endif
}
struct Binding {lie_q8_k_row_pairs_binding io;lie_qwen_dense_request request;};
static void bytes(gzFile f,const void*p,size_t n){require(gzwrite(f,p,unsigned(n))==int(n),"Archive write failed");}
static void record(gzFile f,uint64_t id,unsigned m,unsigned kind,unsigned ref,
 const std::vector<Weight>&w,const std::vector<Input>&x,
 const std::vector<float>&a,const std::vector<float>&b) {
 uint64_t header[8]={id,m,kind,ref,w.size(),x.size(),a.size(),0};
 bytes(f,header,sizeof(header));bytes(f,w.data(),w.size()*sizeof(Weight));bytes(f,x.data(),x.size()*sizeof(Input));
 bytes(f,a.data(),a.size()*4);bytes(f,b.data(),b.size()*4);
}
static void graph_check(hipGraph_t graph,hipStream_t stream,const char*label,
 const std::vector<Binding>&bindings,int timing_arm=-1) {
 const unsigned count=bindings.size();require(timing_arm<0?count==2:(count==3&&timing_arm<2),"Graph scope differs");
 size_t n=0;check(hipGraphGetNodes(graph,nullptr,&n));require(n==count,"Graph node count differs");
 std::vector<hipGraphNode_t>nodes(n);check(hipGraphGetNodes(graph,nodes.data(),&n));
 std::vector<unsigned>ids(n);unsigned seen=0;
 for(unsigned bank=0;bank<count;++bank){const auto&b=bindings[bank];
  std::printf("{\"graph_bank\":\"%s\",\"bank\":%u,\"m\":%u,\"k\":%u,\"weights\":%llu,\"input\":%llu,\"output\":%llu,\"weight_bytes\":%zu,\"input_bytes\":%zu,\"output_bytes\":%zu}\n",label,bank,b.request.m,b.request.k,(unsigned long long)(uintptr_t)b.io.weights,(unsigned long long)(uintptr_t)b.io.input,(unsigned long long)(uintptr_t)b.io.output,b.io.weight_bytes,b.io.input_bytes,b.io.output_bytes);
 }
 for(size_t i=0;i<n;++i){
  hipGraphNodeType type{};check(hipGraphNodeGetType(nodes[i],&type));require(type==hipGraphNodeTypeKernel,"Non-kernel graph node");
  hipKernelNodeParams p{};check(hipGraphKernelNodeGetParams(nodes[i],&p));const char*name=hipKernelNameRefByPtr(p.func,stream);require(name,"Missing graph symbol");
  uint32_t grid[]={p.gridDim.x,p.gridDim.y,p.gridDim.z},block[]={p.blockDim.x,p.blockDim.y,p.blockDim.z};bool found=false;
  for(unsigned bank=0;bank<count;++bank){const unsigned arm=timing_arm<0?bank:unsigned(timing_arm);
   if(!(seen&(1u<<bank))&&!std::strcmp(name,Names[arm])&&candidate_graph_check(&bindings[bank].io,&bindings[bank].request,arm,p.kernelParams,3,grid,block,p.sharedMemBytes)){
    ids[i]=bank;seen|=1u<<bank;found=true;
    std::printf("{\"graph_node\":\"%s\",\"bank\":%u,\"arm\":%u,\"symbol\":\"%s\",\"grid\":[%u,%u,%u],\"block\":[%u,%u,%u],\"dynamic_lds\":%zu,\"arguments\":[",label,bank,arm,name,grid[0],grid[1],grid[2],block[0],block[1],block[2],size_t(p.sharedMemBytes));
    for(unsigned j=0;j<3;++j){uintptr_t v;std::memcpy(&v,p.kernelParams[j],sizeof(v));std::printf("%s%llu",j?",":"",(unsigned long long)v);}std::puts("]}");break;
   }
  }require(found,"Wrong graph function/arguments/geometry/bank");
 }
 require(seen==(1u<<count)-1,"Missing graph bank");size_t ec=0;check(hipGraphGetEdges(graph,nullptr,nullptr,&ec));require(ec==count-1,"Graph edge count differs");
 std::vector<hipGraphNode_t>from(ec),to(ec);check(hipGraphGetEdges(graph,from.data(),to.data(),&ec));unsigned edges=0;
 for(size_t i=0;i<ec;++i){auto a=std::find(nodes.begin(),nodes.end(),from[i]),b=std::find(nodes.begin(),nodes.end(),to[i]);require(a!=nodes.end()&&b!=nodes.end(),"Unknown edge");unsigned x=ids[a-nodes.begin()],y=ids[b-nodes.begin()];require(y==x+1&&!(edges&(1u<<x)),"Wrong graph dependency");edges|=1u<<x;std::printf("{\"graph_edge\":\"%s\",\"from\":%u,\"to\":%u}\n",label,x,y);}
 require(edges==(1u<<(count-1))-1,"Missing graph dependency");
}
int main(int argc,char**argv){
 if(argc==2&&!std::strcmp(argv[1],"--build-info")){
#ifdef LIE_Q8_SUBWAVE_PAIRS_QUALIFICATION
  std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"q8-subwave-pairs\",\"native_threads\":64,\"candidate_threads\":32,\"native_output_rows\":1,\"candidate_output_rows\":2,\"conditioning_replays\":8,\"original_Q8_bytes\":true}");
#elif defined(LIE_Q8_CU_MODE_QUALIFICATION)
  std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"q8-cu-mode\",\"native_threads\":64,\"candidate_threads\":64,\"native_output_rows\":1,\"candidate_output_rows\":1,\"conditioning_replays\":8,\"candidate_CU_mode\":true}");
#elif defined(LIE_Q8_PAIRED_TRANSPORT_QUALIFICATION)
  std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"q8-k-paired-transport\",\"native_threads\":64,\"candidate_threads\":64,\"native_output_rows\":1,\"candidate_output_rows\":1,\"conditioning_replays\":8,\"paired_LDS_bits\":64}");
#elif defined(LIE_Q8_AR_WEIGHT_ADDRESS_QUALIFICATION)
  std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"q8-ar-weight-address\",\"native_threads\":64,\"candidate_threads\":64,\"native_output_rows\":1,\"candidate_output_rows\":1,\"conditioning_replays\":8,\"original_AoS_bytes\":true,\"buffer_weight_addresses\":true}");
#elif defined(LIE_Q8_LOCAL_OWNER_QUALIFICATION)
  std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"q8-local-owner\",\"native_threads\":64,\"candidate_threads\":64,\"native_output_rows\":1,\"candidate_output_rows\":1,\"conditioning_replays\":8,\"wave0_products_in_registers\":true,\"shared_cross_wave_groups\":5}");
#elif defined(LIE_Q8_COMPACT_SCALES_QUALIFICATION)
#ifdef LIE_Q8_SCALE_PUBLICATION_QUALIFICATION
  std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"q8-scale-publication\",\"native_threads\":64,\"candidate_threads\":64,\"native_output_rows\":1,\"candidate_output_rows\":1,\"conditioning_replays\":8,\"publication_mask_hoisted\":true}");
#else
  std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"q8-compact-scales\",\"native_threads\":64,\"candidate_threads\":64,\"native_output_rows\":1,\"candidate_output_rows\":1,\"conditioning_replays\":8}");
#endif
#elif defined(LIE_Q8_K_PARALLEL_PAIRS_QUALIFICATION)
  std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"q8-k-parallel-pairs\",\"native_threads\":64,\"candidate_threads\":128,\"native_output_rows\":1,\"candidate_output_rows\":2}");
#else
  std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"q8-k-row-pairs\",\"threads\":64,\"native_output_rows\":1,\"candidate_output_rows\":2}");
#endif
  return 0;}
 if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
 int fd=open(argv[2],O_CREAT|O_EXCL|O_WRONLY,0600);if(fd<0)return 2;gzFile archive=gzdopen(fd,"wb1");if(!archive){close(fd);return 2;}
 Owned own;unsigned records=0,cases=0,graphs=0,timed=0,refusals=0;bool complete=false;
 try{
  hipDeviceProp_t device{};check(hipGetDeviceProperties(&device,0));require(!std::strncmp(device.gcnArchName,"gfx1151",7)&&(device.gcnArchName[7]=='\0'||device.gcnArchName[7]==':')&&device.warpSize==32,"Unexpected device");
  check(hipStreamCreateWithFlags(&own.stream,hipStreamNonBlocking));bytes(archive,"LIEQ8R01",8);
  auto*w=own.take<Weight>(size_t(MaxM)*Stride+2*G);auto*x=own.take<Input>(Stride+2*G);auto*a=own.take<float>(MaxM+2*G);auto*b=own.take<float>(MaxM+2*G);
  std::vector<Weight>hw;std::vector<Input>hx;std::vector<float>blank(MaxM+2*G,-83.125f),previous;
  auto prepare=[&](unsigned pattern,unsigned m,unsigned salt=0){
   std::fill(blank.begin(),blank.end(),-83.125f);std::fill(blank.begin()+G,blank.begin()+G+m,std::bit_cast<float>(0x7fc0a5a5u));
   hw.resize(size_t(m)*Stride+2*G);hx.resize(Stride+2*G);uint32_t seed=0x2812c7a5u+pattern+salt*317;
   for(auto&v:hw){auto q=rng(seed);v.d=uint16_t(((8+q%9)<<10)|(q&1023)|((q&1)?0x8000:0));if(pattern==3)v.d=uint16_t(1+q%1023);if(pattern==4)v.d=0;for(unsigned j=0;j<32;++j){v.q[j]=int8_t(rng(seed));if(pattern==1)v.q[j]=j%2?-128:127;if(pattern==2&&j%5)v.q[j]=0;}}
   for(auto&v:hx){auto q=rng(seed);v.ds[0]=uint16_t(((8+q%9)<<10)|(q&1023));v.ds[1]=0;if(pattern==3)v.ds[0]=uint16_t(1+q%1023);for(unsigned j=0;j<32;++j){v.q[j]=int8_t(rng(seed));if(pattern==1)v.q[j]=j%2?127:-128;if(pattern==2)v.q[j]=j%2?127:-127;}}
   put(w,hw);put(x,hx);
  };
  auto binding=[&](const Weight*ww,const Input*xx,float*yy,unsigned m){return Binding{{ww,xx,yy,size_t(m)*Stride*sizeof(Weight),Stride*sizeof(Input),size_t(m)*4},{LIE_GGUF_Q8_0,K,m,1,false,0}};};
  auto run=[&](const Binding&v,unsigned arm){int rc=arm?candidate_submit(&v.io,&v.request,own.stream):lie_hip_qwen_q8_vector_k_cooperative(v.io.weights,v.io.input,v.io.output,&v.request,own.stream);require(rc==0,"Consumer refused");};
  auto launch=[&](unsigned m){run(binding(w+G,x+G,a+G,m),0);run(binding(w+G,x+G,b+G,m),1);};
  auto verify=[&](unsigned m,bool changed){
   auto av=get(a,blank.size()),bv=get(b,blank.size());
#if defined(LIE_Q8_SUBWAVE_PAIRS_QUALIFICATION) || defined(LIE_Q8_CU_MODE_QUALIFICATION)
   // Preserve the complete first failing pair without relaxing the gate.
   if(diff(av,bv)){record(archive,records++,m,0,0,hw,hx,av,bv);std::printf("{\"failed_numerical_case\":%u,\"m\":%u,\"record\":%u}\n",cases,m,records-1);}
#endif
   require(!diff(av,bv),"Complete output differs");
   for(size_t i=0;i<av.size();++i)if(i<G||i>=G+m)require(av[i]==blank[i],"Output guard/inactive tail changed");else require(std::isfinite(av[i]),"Nonfinite output");
   double error=0;require(!oracle(hw,hx,bv,1,m,K,G,error),"Encoded FP64 witness differs");
   auto bad=bv;bad[G+m/2]=std::bit_cast<float>(std::bit_cast<uint32_t>(bad[G+m/2])^1u);require(diff(av,bad)==1,"One-bit defect accepted");
   if(changed)require(!previous.empty()&&diff(previous,bv)>0,"Changed activation was ignored");previous=bv;
   require(unchanged(w,hw)&&unchanged(x,hx),"Immutable operand changed");record(archive,records++,m,0,0,hw,hx,av,bv);
   std::printf("{\"case\":%u,\"m\":%u,\"changed_graph\":%s,\"fp64_max_abs\":%.9g}\n",cases++,m,changed?"true":"false",error);
  };
  for(unsigned m:{16384u,13312u})for(unsigned pattern=0;pattern<5;++pattern){prepare(pattern,m);put(a,blank);put(b,blank);launch(m);check(hipStreamSynchronize(own.stream));verify(m,false);}
  prepare(0,MaxM);put(a,blank);put(b,blank);launch(MaxM);check(hipStreamSynchronize(own.stream));previous=get(b,blank.size());
  hipGraph_t graph=nullptr;check(hipStreamBeginCapture(own.stream,hipStreamCaptureModeThreadLocal));launch(MaxM);check(hipStreamEndCapture(own.stream,&graph));own.graphs.push_back(graph);
  graph_check(graph,own.stream,"changed",{binding(w+G,x+G,a+G,MaxM),binding(w+G,x+G,b+G,MaxM)});
  hipGraphExec_t exec=nullptr;check(hipGraphInstantiate(&exec,graph,nullptr,nullptr,0));own.execs.push_back(exec);
  for(unsigned replay=0;replay<3;++replay){for(auto&v:hx){for(auto&q:v.q)q=int8_t(int(q)*3+int(replay)+7);v.ds[0]=uint16_t(0x3000+replay*32);}put(x,hx);put(a,blank);put(b,blank);check(hipGraphLaunch(exec,own.stream));check(hipStreamSynchronize(own.stream));verify(MaxM,true);++graphs;}
  hipEvent_t begin=nullptr,end=nullptr;check(hipEventCreate(&begin));check(hipEventCreate(&end));own.events.push_back(begin);own.events.push_back(end);
  for(unsigned m:{16384u,13312u}){
   std::array<Weight*,3>bw;std::array<Input*,3>bx;std::array<float*,3>ba,bb;
   std::array<std::vector<Weight>,3>sw;std::array<std::vector<Input>,3>sx;std::array<std::vector<float>,3>reference;std::array<unsigned,3>refids;
   for(unsigned bank=0;bank<3;++bank){prepare(0,m,bank+23);sw[bank]=hw;sx[bank]=hx;bw[bank]=own.take<Weight>(hw.size());bx[bank]=own.take<Input>(hx.size());ba[bank]=own.take<float>(blank.size());bb[bank]=own.take<float>(blank.size());put(bw[bank],hw);put(bx[bank],hx);put(ba[bank],blank);put(bb[bank],blank);
    run(binding(bw[bank]+G,bx[bank]+G,ba[bank]+G,m),0);run(binding(bw[bank]+G,bx[bank]+G,bb[bank]+G,m),1);check(hipStreamSynchronize(own.stream));
    reference[bank]=get(ba[bank],blank.size());auto bv=get(bb[bank],blank.size());double error=0;require(!diff(reference[bank],bv)&&!oracle(hw,hx,bv,1,m,K,G,error),"Timing reference invalid");refids[bank]=records;record(archive,records++,m,1,bank,hw,hx,reference[bank],bv);
   }
   std::array<hipGraphExec_t,2>chain;
   for(unsigned arm=0;arm<2;++arm){std::vector<Binding>bindings;for(unsigned bank=0;bank<3;++bank)bindings.push_back(binding(bw[bank]+G,bx[bank]+G,(arm?bb[bank]:ba[bank])+G,m));
    hipGraph_t g=nullptr;check(hipStreamBeginCapture(own.stream,hipStreamCaptureModeThreadLocal));for(auto&v:bindings)run(v,arm);check(hipStreamEndCapture(own.stream,&g));own.graphs.push_back(g);std::string label="timing-"+std::to_string(m)+"-"+std::to_string(arm);graph_check(g,own.stream,label.c_str(),bindings,arm);hipGraphExec_t e=nullptr;check(hipGraphInstantiate(&e,g,nullptr,nullptr,0));own.execs.push_back(e);chain[arm]=e;
   }
   for(unsigned round=0;round<14;++round){float ms[2]{};
    for(unsigned order=0;order<2;++order){unsigned arm=(round+order)%2;
#ifdef LIE_Q8_ONE_ROW_CONDITIONED_QUALIFICATION
     for(unsigned repeat=0;repeat<8;++repeat)check(hipGraphLaunch(chain[arm],own.stream));
     check(hipStreamSynchronize(own.stream));
#endif
     check(hipEventRecord(begin,own.stream));for(unsigned repeat=0;repeat<32;++repeat)check(hipGraphLaunch(chain[arm],own.stream));check(hipEventRecord(end,own.stream));check(hipEventSynchronize(end));check(hipEventElapsedTime(&ms[arm],begin,end));}
    for(unsigned bank=0;bank<3;++bank){auto av=get(ba[bank],blank.size()),bv=get(bb[bank],blank.size());require(!diff(reference[bank],av)&&!diff(reference[bank],bv),"Timed full output differs");record(archive,records++,m,2,refids[bank],{},{},av,bv);timed+=2;}
#ifdef LIE_Q8_ONE_ROW_CONDITIONED_QUALIFICATION
    std::printf("{\"timing_round\":%u,\"m\":%u,\"warmup\":%s,\"first\":%u,\"calls\":96,\"conditioning_replays\":8,\"native_ms\":%.9g,\"candidate_ms\":%.9g}\n",round,m,round<2?"true":"false",round%2,ms[0],ms[1]);
#else
    std::printf("{\"timing_round\":%u,\"m\":%u,\"warmup\":%s,\"first\":%u,\"calls\":96,\"native_ms\":%.9g,\"paired_ms\":%.9g}\n",round,m,round<2?"true":"false",round%2,ms[0],ms[1]);
#endif
   }
   for(unsigned bank=0;bank<3;++bank)require(unchanged(bw[bank],sw[bank])&&unchanged(bx[bank],sx[bank]),"Timed immutable operand changed");
  }
  Binding valid=binding(w+G,x+G,b+G,MaxM);put(b,blank);
  for(unsigned defect=0;defect<21;++defect){auto q=valid.io;auto req=valid.request;const lie_qwen_dense_request*rp=&req;
   switch(defect){case 0:q.weights=nullptr;break;case 1:q.input=nullptr;break;case 2:q.output=nullptr;break;case 3:rp=nullptr;break;case 4:q.weights=static_cast<const char*>(q.weights)+1;break;case 5:q.input=static_cast<const char*>(q.input)+2;break;case 6:q.output=reinterpret_cast<float*>(reinterpret_cast<char*>(q.output)+1);break;case 7:--q.weight_bytes;break;case 8:--q.input_bytes;break;case 9:--q.output_bytes;break;case 10:q.output=const_cast<float*>(static_cast<const float*>(q.weights));break;case 11:q.output=const_cast<float*>(static_cast<const float*>(q.input));break;case 12:req.prefill=true;break;case 13:req.rows=0;break;case 14:req.rows=2;break;case 15:req.m=0;break;case 16:req.m=1;break;case 17:req.m=13311;break;case 18:req.m=16383;break;case 19:req.k=2592;break;case 20:req.storage_type=LIE_GGUF_F16;break;}
   require(candidate_submit(&q,rp,own.stream)==-1,"Invalid binding admitted");++refusals;
  }
  check(hipStreamSynchronize(own.stream));require(unchanged(b,blank),"Rejected binding wrote output");complete=true;
 }catch(const std::exception&e){std::fprintf(stderr,"Q8 row pairs: %s\n",e.what());}
 bool retired=own.close(),closed=gzclose(archive)==Z_OK;
 std::printf("{\"complete\":%s,\"cases\":%u,\"records\":%u,\"graph_replays\":%u,\"refusals\":%u,\"timed_complete_arrays\":%u,\"closed\":%s,\"archive_closed\":%s,\"model_inference\":false}\n",complete?"true":"false",cases,records,graphs,refusals,timed,retired?"true":"false",closed?"true":"false");
 return complete&&cases==13&&records==103&&graphs==3&&refusals==21&&timed==168&&retired&&closed?0:1;
}
