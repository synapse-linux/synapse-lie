// SPDX-License-Identifier: MIT
// Synthetic full-array qualification. No original-model inference.
#include "indexer-query-pair.h"
#include "lie/hip_qwen_attention.h"
#include "capture-loaded-hip-code.hpp"
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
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
#include <string>
#include <vector>
static void require(bool ok,const char* s){if(!ok)throw std::runtime_error(s);}
static void check(hipError_t e){if(e!=hipSuccess)throw std::runtime_error(hipGetErrorString(e));}
struct Owned {
 hipStream_t stream{};std::vector<void*>buffers;std::vector<hipGraph_t>graphs;
 std::vector<hipGraphExec_t>execs;std::vector<hipEvent_t>events;
 bool closed=false,close_ok=false;
 Owned()=default;Owned(const Owned&)=delete;Owned&operator=(const Owned&)=delete;
 ~Owned(){if(!closed)(void)close();}
 template<class T>T* take(size_t n){void*p{};check(hipMalloc(&p,n*sizeof(T)));buffers.push_back(p);return static_cast<T*>(p);}
 bool close(){if(closed)return close_ok;bool ok=hipDeviceSynchronize()==hipSuccess;
  for(auto x:events)if(hipEventDestroy(x)!=hipSuccess)ok=false;
  for(auto x:execs)if(hipGraphExecDestroy(x)!=hipSuccess)ok=false;
  for(auto x:graphs)if(hipGraphDestroy(x)!=hipSuccess)ok=false;
  if(stream&&hipStreamDestroy(stream)!=hipSuccess)ok=false;
  for(auto x:buffers)if(hipFree(x)!=hipSuccess)ok=false;
  events.clear();execs.clear();graphs.clear();buffers.clear();stream=nullptr;
  closed=true;close_ok=ok;return ok;}
};
static constexpr unsigned G=16,Poison=0xa5a5a5a5;
#ifdef LIE_QUALIFY_INDEXER_FLOAT_CARRY
static constexpr bool CarryStudy=true;
extern "C" bool lie_hip_qwen_indexer_float_carry(const lie_indexer_pair_binding*,void*);
#else
static constexpr bool CarryStudy=false;
#endif
static constexpr unsigned Arms=CarryStudy?3:2;
static constexpr std::array<unsigned,4> Depths={8192,32768,131072,262144};
static constexpr unsigned DepthCount=CarryStudy?4:3;
// All six permutations balance the positions and pairwise order of three arms.
static constexpr unsigned Orders[6][3]={{0,1,2},{2,1,0},{1,2,0},{0,2,1},{2,0,1},{1,0,2}};
struct Spec{unsigned rows,start,first,ratio,budget,blocks,pattern;};
static constexpr Spec cases[]={
 {2,0,0,4,512,1024,0},{3,2050,0,4,512,1024,0},
 {17,4096,11,4,512,2048,0},{31,8190,17,4,512,4096,0},
 {32,8191,3,4,512,4096,0},{33,16360,0,4,512,8192,0},
 {127,32641,19,4,512,16384,0},{128,65408,7,4,512,32768,0},
 {129,130943,5,4,512,65600,0},{511,130561,0,4,512,65600,0},
 {512,130560,0,4,512,65600,0},{513,130559,0,4,512,65600,0},
 {17,32751,0,4,512,16384,1},{17,32751,0,4,512,16384,2},
 {17,32751,0,4,512,16384,3},{17,32751,0,4,512,16384,4}};
static constexpr Spec long_cases[]={
 {129,262015,5,4,512,65600,0},{511,261633,0,4,512,65600,0},
 {512,261632,0,4,512,65600,0},{513,261631,0,4,512,65600,0},
 {17,262127,0,4,512,65600,1},{17,262127,0,4,512,65600,2},
 {17,262127,0,4,512,65600,3},{17,262127,0,4,512,65600,4}};
static constexpr unsigned CaseCount=std::size(cases)+(CarryStudy?std::size(long_cases):0);
static constexpr unsigned RecordCount=CaseCount+3+DepthCount*(3+14*3);
static constexpr unsigned TimedArrayCount=DepthCount*14*3*Arms*2;
static uint32_t rng(uint32_t&v){v^=v<<13;v^=v>>17;v^=v<<5;return v;}
template<class T>static void put(T*p,const std::vector<T>&v){check(hipMemcpy(p,v.data(),v.size()*sizeof(T),hipMemcpyHostToDevice));}
template<class T>static std::vector<T>get(const T*p,size_t n){std::vector<T>v(n);check(hipMemcpy(v.data(),p,n*sizeof(T),hipMemcpyDeviceToHost));return v;}
template<class T>static bool exact(const std::vector<T>&a,const std::vector<T>&b){return a.size()==b.size()&&!std::memcmp(a.data(),b.data(),a.size()*sizeof(T));}
struct Data {
 Spec s;unsigned words;std::vector<float>q;std::vector<uint16_t>k;
 std::vector<uint32_t>position;float*dq{};uint16_t*dk{};uint32_t*dp{};
 std::array<float*,Arms>ds{};std::array<uint32_t*,Arms>dm{};
 size_t scores,masks;
 Data(Owned&o,hipStream_t stream,Spec spec,unsigned salt):s(spec),words((s.blocks+31)/32),
  q(size_t(s.rows)*512+2*G,-83.125f),k(size_t(s.blocks)*128+2*G,0x3555),
  position(2*G+1,Poison),scores(size_t(s.rows)*s.blocks+2*G),masks(size_t(s.rows)*words+2*G){
  uint32_t state=0xa71d2f35u+salt*317;
  for(size_t i=G;i<q.size()-G;++i){
   const uint32_t bits=rng(state);
   float value=std::bit_cast<float>((bits&0x80000000u)|((118+bits%12)<<23)|(bits&0x7fffffu));
   if(s.pattern==1)value=0;
   if(s.pattern==3){unsigned d=unsigned((i-G)%128),group=d/32;
    value=group==0?8193.375f:group==2?-8193.375f:float(d+1)*0x1.23456p-12f;}
   q[i]=value;
  }
  for(unsigned b=0;b<s.blocks;++b)for(unsigned d=0;d<128;++d){
   const uint32_t bits=rng(state);
   float value=0.0f;
   if(s.pattern==2)value=float(int((b%7+d*3)%17)-8)/16.0f;
   if(s.pattern==3)value=(d&1?-1.0f:1.0f)*float(1+(d%4))/128.0f;
   k[G+size_t(b)*128+d]=s.pattern==4
      ? uint16_t((rng(state)&0x8000u)|(1+rng(state)%1023))
      : s.pattern==2||s.pattern==3 ? std::bit_cast<uint16_t>(__float2half_rn(value))
      : uint16_t(((bits>>16)&0x8000u)|((8+bits%8)<<10)|(bits&1023u));
  }
  position[G]=s.start;
  dq=o.take<float>(q.size());dk=o.take<uint16_t>(k.size());dp=o.take<uint32_t>(position.size());
  put(dq,q);put(dk,k);put(dp,position);
  for(unsigned arm=0;arm<Arms;++arm){ds[arm]=o.take<float>(scores);dm[arm]=o.take<uint32_t>(masks);}
  poison(stream);
 }
 // Initializers and consumers must share the explicit nonblocking stream.
 // Default-stream fills have no ordering edge to these score/mark launches.
 // Fills precede both event markers, so initialization is not timed.
 void poison(hipStream_t stream){for(unsigned arm=0;arm<Arms;++arm){check(hipMemsetAsync(ds[arm],0xa5,scores*4,stream));check(hipMemsetAsync(dm[arm],0xa5,masks*4,stream));}}
 lie_indexer_pair_binding binding(unsigned arm)const{return {dq+G,dk+G,dm[arm]+G,ds[arm]+G,dp+G,
  size_t(s.rows)*512*4,size_t(s.blocks)*128*2,size_t(s.rows)*words*4,size_t(s.rows)*s.blocks*4,
  s.rows,s.first,s.ratio,s.budget,words,s.blocks};}
 void run(unsigned arm,hipStream_t stream){auto b=binding(arm);
#ifdef LIE_QUALIFY_INDEXER_FLOAT_CARRY
  if(arm==2)require(lie_hip_qwen_indexer_float_carry(&b,stream),"Float carry entry refused");
  else
#endif
  if(arm==1)require(lie_qualify_indexer_query_pair(&b,stream),"Pair entry refused");
  else require(lie_hip_qwen_attention_select(b.query,b.keys,b.mask,b.scores,b.rows,b.position,
    b.first_token,4,128,b.ratio,b.budget,b.mask_words,b.max_blocks,stream),"Native entry refused");
  check(hipGetLastError());}
 bool immutable()const{return exact(q,get(dq,q.size()))&&exact(k,get(dk,k.size()))&&exact(position,get(dp,position.size()));}
};
static void bytes(gzFile f,const void*p,size_t n){auto*x=static_cast<const unsigned char*>(p);while(n){unsigned take=unsigned(std::min<size_t>(n,1u<<20));require(gzwrite(f,x,take)==int(take),"Array archive write");x+=take;n-=take;}}
static void header(gzFile f,const std::string&text){uint64_t n=text.size();bytes(f,&n,8);bytes(f,text.data(),text.size());}
template<class T>static void interleaved(gzFile f,const std::array<std::vector<T>,Arms>&arms){size_t n=arms[0].size()*sizeof(T);for(const auto&a:arms)require(a.size()==arms[0].size(),"Arm size");for(size_t at=0;at<n;at+=16384){size_t take=std::min<size_t>(16384,n-at);for(const auto&a:arms)bytes(f,reinterpret_cast<const unsigned char*>(a.data())+at,take);}}
struct Arrays{std::vector<uint32_t>scores,mask;};
static std::string meta(const Data&d,unsigned id,const char*kind,unsigned ref){char b[1024];std::snprintf(b,sizeof b,"{\"record\":%u,\"kind\":\"%s\",\"reference\":%u,\"rows\":%u,\"start\":%u,\"first\":%u,\"ratio\":%u,\"budget\":%u,\"blocks\":%u,\"words\":%u,\"pattern\":%u,\"query_count\":%zu,\"key_count\":%zu,\"score_count\":%zu,\"mask_count\":%zu}",id,kind,ref,d.s.rows,d.s.start,d.s.first,d.s.ratio,d.s.budget,d.s.blocks,d.words,d.s.pattern,d.q.size(),d.k.size(),d.scores,d.masks);return b;}
static Arrays retain(gzFile f,Data&d,unsigned id,const char*kind,unsigned ref){
 std::array<std::vector<uint32_t>,Arms>scores,masks;
 for(unsigned arm=0;arm<Arms;++arm){scores[arm]=get(reinterpret_cast<uint32_t*>(d.ds[arm]),d.scores);masks[arm]=get(d.dm[arm],d.masks);}
 auto&a=scores[0];auto&m=masks[0];
 // Preserve full failing arrays before the assertions too.
 header(f,meta(d,id,kind,ref));bytes(f,d.q.data(),d.q.size()*4);bytes(f,d.k.data(),d.k.size()*2);interleaved(f,scores);interleaved(f,masks);
 for(unsigned arm=1;arm<Arms;++arm)require(exact(a,scores[arm])&&exact(m,masks[arm]),"Complete scores/masks differ");
 for(size_t i=0;i<G;++i)require(a[i]==Poison&&a[a.size()-1-i]==Poison&&m[i]==Poison&&m[m.size()-1-i]==Poison,"Output guard");
 for(unsigned t=0;t<d.s.rows;++t){unsigned live=(d.s.start+d.s.first+t+1)/d.s.ratio;
  for(unsigned key=0;key<d.s.blocks;++key){auto bits=a[G+size_t(t)*d.s.blocks+key];
   if(live<=d.s.budget||key>=live)require(bits==Poison,"Inactive score changed");
   else require(bits!=Poison&&bits<0x7f800000u,"Nonfinite/negative/unwritten score");}}
 require(d.immutable(),"Immutable input/position changed");
 std::printf("{\"record\":%u,\"kind\":\"%s\",\"rows\":%u,\"exact\":true,\"guards\":true,\"immutable\":true}\n",id,kind,d.s.rows);
 return {std::move(a),std::move(m)};
}
static void graph_contract(hipGraph_t g,unsigned rows,unsigned blocks){
 size_t n=0;check(hipGraphGetNodes(g,nullptr,&n));require(n==2*Arms,"Graph score+mark chains");
 std::vector<hipGraphNode_t>nodes(n);check(hipGraphGetNodes(g,nodes.data(),&n));
 void*nativescore{},*mark{};std::vector<void*>paired;unsigned marks=0;
 for(auto node:nodes){hipGraphNodeType type;check(hipGraphNodeGetType(node,&type));require(type==hipGraphNodeTypeKernel,"Non-kernel graph node");hipKernelNodeParams p{};check(hipGraphKernelNodeGetParams(node,&p));
  require(p.blockDim.x==256&&p.blockDim.y==1&&p.blockDim.z==1&&p.gridDim.z==1,"Graph block");
  if(p.gridDim.y==(blocks+255)/256){if(p.gridDim.x==rows){require(!nativescore,"Duplicate native scorer");nativescore=p.func;}else if(p.gridDim.x==(rows+1)/2)paired.push_back(p.func);else require(false,"Graph score rows");}
  else{require(p.gridDim.x==rows&&p.gridDim.y==1,"Graph mark grid");if(mark)require(mark==p.func,"Mark kernel changed");mark=p.func;++marks;}}
 require(marks==Arms&&mark&&nativescore&&paired.size()==Arms-1&&mark!=nativescore,"Graph entries not bound");
 for(size_t i=0;i<paired.size();++i){require(paired[i]&&paired[i]!=mark&&paired[i]!=nativescore,"Graph scorer alias");for(size_t j=0;j<i;++j)require(paired[i]!=paired[j],"Paired/carry scorer alias");}
}
static void timing_graph_contract(const hipGraph_t (&graphs)[Arms],unsigned depth){
 void*scorer[Arms]{};void*mark{};
 for(unsigned arm=0;arm<Arms;++arm){
  size_t count=0;check(hipGraphGetNodes(graphs[arm],nullptr,&count));require(count==6,"Timing graph node count");
  std::vector<hipGraphNode_t>nodes(count);check(hipGraphGetNodes(graphs[arm],nodes.data(),&count));unsigned scores=0,marks=0;
  for(auto node:nodes){hipGraphNodeType type;check(hipGraphNodeGetType(node,&type));require(type==hipGraphNodeTypeKernel,"Timing nonkernel node");hipKernelNodeParams p{};check(hipGraphKernelNodeGetParams(node,&p));
   require(p.blockDim.x==256&&p.blockDim.y==1&&p.blockDim.z==1&&p.gridDim.z==1,"Timing block/grid");
   if(p.gridDim.y==257){require(p.gridDim.x==(arm?256u:512u),"Timing query count");if(scorer[arm])require(scorer[arm]==p.func,"Timing score changed");scorer[arm]=p.func;++scores;}
   else{require(p.gridDim.x==512&&p.gridDim.y==1,"Timing mark grid");if(mark)require(mark==p.func,"Timing mark changed");mark=p.func;++marks;}}
  require(scores==3&&marks==3,"Timing score/mark count");
 }
 for(unsigned arm=0;arm<Arms;++arm){require(scorer[arm]&&scorer[arm]!=mark,"Timing entry missing");for(unsigned other=0;other<arm;++other)require(scorer[arm]!=scorer[other],"Timing scorer alias");}
 if(CarryStudy)std::printf("{\"timing_graph_contract\":true,\"depth\":%u,\"nodes_per_arm\":6,\"score_x\":[512,256,256],\"score_y\":257,\"threads\":256,\"same_mark\":true,\"distinct_scorers\":3}\n",depth);
 else std::printf("{\"timing_graph_contract\":true,\"depth\":%u,\"nodes_per_arm\":6,\"native_score_x\":512,\"candidate_score_x\":256,\"score_y\":257,\"threads\":256,\"same_mark\":true}\n",depth);
}
int main(int argc,char**argv){
 if(CarryStudy&&argc==2&&!std::strcmp(argv[1],"--build-info")){std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"indexer-float-carry\",\"arms\":[\"native\",\"paired\",\"float-carry\"],\"contexts\":[8192,32768,131072,262144],\"numeric_cases\":24,\"queries\":\"F32\",\"pooled_keys\":\"F16\",\"scores\":\"F32\",\"unchanged_mark\":true,\"performance_assessed\":false}");return 0;}
 if(argc==2&&!std::strcmp(argv[1],"--build-info")){std::puts("{\"synthetic\":true,\"model_inference\":false,\"target\":\"gfx1151\",\"operator\":\"indexer-query-pair\",\"queries\":\"F32\",\"pooled_keys\":\"F16\",\"scores\":\"F32\",\"unchanged_mark\":true,\"performance_assessed\":false}");return 0;}
 if(argc!=3||std::strcmp(argv[1],"--qualify"))return 2;
 int fd=open(argv[2],O_WRONLY|O_CREAT|O_EXCL,0600);if(fd<0)return 2;
 gzFile archive=gzdopen(fd,"wb1");if(!archive){close(fd);return 2;}
 Owned o;unsigned records=0,replays=0,timings=0,timed_arrays=0;bool complete=false;
 try{
  hipDeviceProp_t dev{};check(hipGetDeviceProperties(&dev,0));require(!std::strncmp(dev.gcnArchName,"gfx1151",7)&&dev.warpSize==32,"Unexpected target");
  bytes(archive,CarryStudy?"LIEIXP02":"LIEIXP01",8);check(hipStreamCreateWithFlags(&o.stream,hipStreamNonBlocking));
  for(unsigned i=0;i<CaseCount;++i){Owned local;Data d(local,o.stream,i<std::size(cases)?cases[i]:long_cases[i-std::size(cases)],i);
   for(unsigned arm=0;arm<Arms;++arm)d.run(arm,o.stream);check(hipStreamSynchronize(o.stream));retain(archive,d,records++,"case",0);
   if(i==0)lie::qualify::capture_loaded_images(std::filesystem::path(argv[2]).parent_path(),CarryStudy);
   require(local.close(),"Case did not retire");}
  {Owned local;Data d(local,o.stream,{513,CarryStudy?261631u:130559u,0,4,512,65600,0},37);hipGraph_t g{};
   check(hipStreamBeginCapture(o.stream,hipStreamCaptureModeThreadLocal));for(unsigned arm=0;arm<Arms;++arm)d.run(arm,o.stream);check(hipStreamEndCapture(o.stream,&g));o.graphs.push_back(g);graph_contract(g,513,65600);
   hipGraphExec_t exec{};check(hipGraphInstantiate(&exec,g,nullptr,nullptr,0));o.execs.push_back(exec);
   if(CarryStudy)std::puts("{\"graph_contract\":true,\"score_blocks\":[513,257,257],\"distinct_scorers\":3,\"mark_functions\":1,\"nodes\":6}");
   else std::puts("{\"graph_contract\":true,\"native_score_blocks\":513,\"pair_score_blocks\":257,\"mark_functions\":1,\"nodes\":4}");
   for(unsigned replay=0;replay<3;++replay){for(size_t i=G;i<d.q.size()-G;++i)d.q[i]*=(replay==1?-0.5f:0.75f);d.s.start-=replay==0?0:4096;d.position[G]=d.s.start;put(d.dq,d.q);put(d.dp,d.position);d.poison(o.stream);check(hipGraphLaunch(exec,o.stream));check(hipStreamSynchronize(o.stream));retain(archive,d,records++,"graph",replay);++replays;}
   // Retire graph before its borrowed buffers; owned vectors still retain handles.
   check(hipGraphExecDestroy(exec));o.execs.pop_back();check(hipGraphDestroy(g));o.graphs.pop_back();require(local.close(),"Graph buffers did not retire");}
  for(unsigned depth_index=0;depth_index<DepthCount;++depth_index){const unsigned depth=Depths[depth_index];
   Owned local;std::vector<Data> banks;banks.reserve(3);std::vector<Arrays>refs;std::vector<unsigned>refids;
   for(unsigned bank=0;bank<3;++bank){banks.emplace_back(local,o.stream,Spec{512,depth-512,0,4,512,65600,0},73+bank);auto&d=banks.back();for(unsigned arm=0;arm<Arms;++arm)d.run(arm,o.stream);check(hipStreamSynchronize(o.stream));refids.push_back(records);refs.push_back(retain(archive,d,records++,"reference",bank));}
   hipGraphExec_t chain[Arms]{};hipGraph_t gs[Arms]{};
   for(unsigned arm=0;arm<Arms;++arm){check(hipStreamBeginCapture(o.stream,hipStreamCaptureModeThreadLocal));for(auto&d:banks)d.run(arm,o.stream);check(hipStreamEndCapture(o.stream,&gs[arm]));o.graphs.push_back(gs[arm]);check(hipGraphInstantiate(&chain[arm],gs[arm],nullptr,nullptr,0));o.execs.push_back(chain[arm]);}
   timing_graph_contract(gs,depth);
   hipEvent_t begin{},end{};check(hipEventCreate(&begin));check(hipEventCreate(&end));o.events.push_back(begin);o.events.push_back(end);
   for(unsigned round=0;round<14;++round){float ms[Arms]{};
    for(auto&d:banks)d.poison(o.stream);
    for(unsigned order=0;order<Arms;++order){unsigned arm=CarryStudy?Orders[round%6][order]:(round+order)%2;check(hipEventRecord(begin,o.stream));for(unsigned repeat=0;repeat<4;++repeat)check(hipGraphLaunch(chain[arm],o.stream));check(hipEventRecord(end,o.stream));check(hipEventSynchronize(end));check(hipEventElapsedTime(&ms[arm],begin,end));}
    for(unsigned bank=0;bank<3;++bank){auto&d=banks[bank];for(unsigned arm=0;arm<Arms;++arm){auto a=get(reinterpret_cast<uint32_t*>(d.ds[arm]),d.scores),m=get(d.dm[arm],d.masks);
      if(!exact(a,refs[bank].scores)||!exact(m,refs[bank].mask)){retain(archive,d,records++,"timed-failure",refids[bank]);require(false,"Timed full output differs");}timed_arrays+=2;}
     // Lossless content reference follows actual full-byte comparisons above.
     header(archive,meta(d,records++,"timed-reference",refids[bank]));}
    for(float value:ms)require(std::isfinite(value)&&value>0,"Invalid event time");
    if constexpr(CarryStudy)std::printf("{\"depth\":%u,\"timing_round\":%u,\"warmup\":%s,\"order\":[%u,%u,%u],\"calls\":12,\"native_ms\":%.9g,\"paired_ms\":%.9g,\"carry_ms\":%.9g}\n",depth,round,round<2?"true":"false",Orders[round%6][0],Orders[round%6][1],Orders[round%6][2],ms[0],ms[1],ms[2]);
    else std::printf("{\"depth\":%u,\"timing_round\":%u,\"warmup\":%s,\"first\":%u,\"calls\":12,\"control_ms\":%.9g,\"candidate_ms\":%.9g}\n",depth,round,round<2?"true":"false",round%2,ms[0],ms[1]);++timings;
   }
   for(auto&d:banks)require(d.immutable(),"Timed operand changed");
   check(hipEventDestroy(begin));o.events.pop_back();check(hipEventDestroy(end));o.events.pop_back();
   for(unsigned arm=0;arm<Arms;++arm){check(hipGraphExecDestroy(chain[arm]));check(hipGraphDestroy(gs[arm]));}o.execs.resize(o.execs.size()-Arms);o.graphs.resize(o.graphs.size()-Arms);require(local.close(),"Timing buffers did not retire");
  }
  complete=true;
 }catch(const std::exception&e){std::fprintf(stderr,"Indexer query-pair: %s\n",e.what());}
 bool retired=o.close();bool closed=gzclose(archive)==Z_OK;
 std::printf("{\"complete\":%s,\"records\":%u,\"graph_replays\":%u,\"%s\":%u,\"timed_full_array_comparisons\":%u,\"retired\":%s,\"archive_closed\":%s,\"model_inference\":false}\n",complete?"true":"false",records,replays,CarryStudy?"timing_rounds":"timing_pairs",timings,timed_arrays,retired?"true":"false",closed?"true":"false");
 return complete&&records==RecordCount&&replays==3&&timings==14*DepthCount&&timed_arrays==TimedArrayCount&&retired&&closed?0:1;
}
