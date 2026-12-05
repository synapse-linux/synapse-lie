// SPDX-License-Identifier: MIT
#include "lie/gpu_graphs.h"
#include "lie/gpu_scratch.h"
#include "lie/matrix_runtime.h"
#include "lie/qwen_hc_up_tile12.h"
#include <algorithm>
#include <cstdlib>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <iostream>
#include <map>
#include <pthread.h>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
static void require(bool ok,const char *why){if(!ok){std::cerr<<why<<'\n';throw std::runtime_error(why);}}
struct OldAllocator {void *context;void *(*allocate)(void*,size_t);void(*release)(void*,void*);};
static_assert(sizeof(OldAllocator)==sizeof(lie_host_allocator));
static_assert(alignof(OldAllocator)==alignof(lie_host_allocator));
static_assert(offsetof(OldAllocator,release)==offsetof(lie_host_allocator,release));
static_assert(sizeof(lie_matrix_allocator)==sizeof(lie_gpu_scratch_allocator));
struct Handle{uint64_t key;};
struct Backend {
 std::vector<std::pair<char,uint64_t>> events;
 std::unordered_set<void*> graphs,executables;
 uint64_t key=0;bool capture=false;
 char failure=0;bool end_closed=false,end_ambiguous=false,partial_exec=false;
 size_t host_live=0,host_calls=0,host_fail=0;
 lie_gpu_graphs *owner=nullptr;bool reenter=false;
 ~Backend(){if(!graphs.empty()||!executables.empty()||host_live||capture)std::abort();}
 lie_status event(char op){events.emplace_back(op,key);return failure==op?LIE_BACKEND_FAILED:LIE_OK;}
};
static lie_status begin(void *v,lie_error*){
 auto &b=*static_cast<Backend*>(v);auto rc=b.event('C');if(!rc)b.capture=true;return rc;
}
static lie_status end(void *v,void **out,bool *ended,lie_error*){
 auto &b=*static_cast<Backend*>(v);auto rc=b.event('E');
 if(*out){require(!b.capture,"retained handle belongs to active capture");*ended=true;return rc;}
 if(!rc||b.end_closed||b.end_ambiguous){b.capture=false;*ended=!b.end_ambiguous;auto *g=new Handle{b.key};b.graphs.insert(g);*out=g;}
 return rc;
}
static lie_status instantiate(void *v,void *graph,void **out,lie_error*){
 auto &b=*static_cast<Backend*>(v);require(b.graphs.contains(graph),"instantiating foreign graph");auto rc=b.event('I');
 if(!rc||b.partial_exec){auto *g=new Handle{static_cast<Handle*>(graph)->key};b.executables.insert(g);*out=g;}
 return rc;
}
static lie_status graph_drop(void *v,void *graph,lie_error*){
 auto &b=*static_cast<Backend*>(v);require(b.graphs.contains(graph),"graph released twice");auto rc=b.event('G');
 if(!rc){b.graphs.erase(graph);delete static_cast<Handle*>(graph);}return rc;
}
static lie_status exec_drop(void *v,void *exec,lie_error*){
 auto &b=*static_cast<Backend*>(v);require(b.executables.contains(exec),"executable released twice");auto rc=b.event('X');
 if(!rc){b.executables.erase(exec);delete static_cast<Handle*>(exec);}return rc;
}
static lie_status launch(void *v,void *exec,lie_error*){
 auto &b=*static_cast<Backend*>(v);require(b.executables.contains(exec),"launch after executable release");
 require(static_cast<Handle*>(exec)->key==b.key,"shape key selects another executable");return b.event('L');
}
static lie_status drain(void *v,lie_error*){
 auto &b=*static_cast<Backend*>(v);require(!b.capture,"draining active capture");return b.event('D');
}
static lie_status body(void *v,lie_error*){
 auto &b=*static_cast<Backend*>(v);
 if(b.reenter){bool present=false;require(lie_gpu_graphs_contains(b.owner,b.key,&present,nullptr)==LIE_BACKEND_FAILED,"callback reentry accepted");}
 return b.event('B');
}
static void *host_allocate(void *v,size_t bytes){auto &b=*static_cast<Backend*>(v);if(++b.host_calls==b.host_fail)return nullptr;auto *p=std::malloc(bytes);if(p)++b.host_live;return p;}
static void host_release(void *v,void *p){auto &b=*static_cast<Backend*>(v);if(p){require(b.host_live>0,"host release underflow");--b.host_live;std::free(p);}}
static lie_gpu_graph_operations operations(Backend &b){return {&b,begin,end,instantiate,graph_drop,exec_drop,launch,drain};}
static lie_gpu_graph_options options(Backend &b){return {LIE_GPU_GRAPHS_ABI,sizeof(lie_gpu_graph_options),0,{&b,host_allocate,host_release}};}
static lie_gpu_graphs *open(Backend &b){auto ops=operations(b);auto opt=options(b);lie_gpu_graphs *g=nullptr;require(lie_gpu_graphs_open(3,&b,&ops,&opt,&g,nullptr)==LIE_OK,"graph open failed");b.owner=g;return g;}
static lie_gpu_graph_info info(lie_gpu_graphs *g){lie_gpu_graph_info i{};require(lie_gpu_graphs_inspect(g,&i,nullptr)==LIE_OK,"graph inspect failed");return i;}
static void close(lie_gpu_graphs *&g){require(lie_gpu_graphs_close(&g,nullptr)==LIE_OK&&!g,"graph close failed");}
namespace original {
using hipStream_t=void*;using hipGraph_t=void*;using hipGraphExec_t=void*;
constexpr int hipStreamCaptureModeThreadLocal=1;
inline Backend *backend=nullptr;
static int hipStreamBeginCapture(hipStream_t,int){return begin(backend,nullptr);}
static int hipStreamEndCapture(hipStream_t,void **graph){bool ended=false;return end(backend,graph,&ended,nullptr);}
static int hipGraphInstantiate(void **exec,void *graph,void*,void*,int){return instantiate(backend,graph,exec,nullptr);}
static int hipGraphDestroy(void *graph){return graph_drop(backend,graph,nullptr);}
static int hipGraphLaunch(void *exec,hipStream_t){return launch(backend,exec,nullptr);}
static int hipStreamSynchronize(hipStream_t){return drain(backend,nullptr);}
static bool Check(int rc,const char*,std::string*){return rc==0;}
struct Session{std::unordered_map<uint64_t,hipGraphExec_t> graphs_;std::unordered_set<uint64_t>warmed_;};
struct Executor{hipStream_t stream_=nullptr;bool Run(Session&,uint64_t,bool,const std::function<bool()>&,std::string*,bool)const;};
#include "reference/gpu_graphs_original.inc"
}
namespace selected {
static void AssignError(std::string *out,const char *s){if(out)*out=s;}
namespace core {enum class SessionMode{kAutoregressive};}
static int hipFree(void*){return original::backend->event('R');}
static bool InvalidateGraphs(lie_gpu_graphs *graphs,lie_gpu_graph_key_filter filter,void *context,bool clear,bool drain,std::string *error){lie_error e{};auto rc=lie_gpu_graphs_invalidate(graphs,filter,context,clear,drain,&e);if(rc)AssignError(error,e.message);return rc==LIE_OK;}
struct Executor {
 bool Run(struct Session&,uint64_t,bool,const std::function<bool()>&,std::string*,bool)const;
 size_t SessionBytes(core::SessionMode,uint32_t,uint32_t depth)const{return 1024+depth*256;}
};
struct Rows{float *rows[64]{};};
struct Linear{Rows conv_snapshots,state_snapshots;};
struct Session {
 lie_gpu_graphs *graphs_;
 explicit Session(lie_gpu_graphs *g):graphs_(g){}
 uint32_t rollback_depth_=0,max_context_=64;size_t rollback_bytes_=0;
 std::vector<void*> rollback_allocations_;
 std::vector<Linear> linear_;
 Rows ple_snapshots_;std::vector<int> ngram_snapshots_;
 const Executor *owner_=nullptr;
 bool TrimRollback(uint32_t,std::string*);
};
#include "reference/gpu_graphs_adapter.inc"
#include "reference/gpu_graphs_trim_adapter.inc"
}
static size_t oracle(){
 size_t compared=0;
 for(uint32_t trial=0;trial<128;++trial){
  Backend old,next;auto *g=open(next);original::backend=&old;
  original::Executor before;original::Session a;selected::Executor after;selected::Session b{g};
  for(uint32_t step=0;step<40;++step){
   uint64_t key=(step*13+trial)%7;if(key==0)key=UINT64_MAX;
   key^=uint64_t(step%3)<<35;
   old.key=next.key=key;bool graph=(step+trial)%5!=0,sync=(step+trial)%3!=0;
   auto old_body=[&](){return body(&old,nullptr)==LIE_OK;};auto new_body=[&](){return body(&next,nullptr)==LIE_OK;};
   std::string ea,eb;require(before.Run(a,key,graph,old_body,&ea,sync)==after.Run(b,key,graph,new_body,&eb,sync),"original result differs");
   require(old.events==next.events,"original eager/capture/replay/drain order changed");
   auto state=info(g);require(state.warmed==a.warmed_.size()&&state.executables==a.graphs_.size(),"original shape state differs");
   ++compared;
  }
  close(g);
  for(auto &[key,exec]:a.graphs_){old.key=key;require(exec_drop(&old,exec,nullptr)==LIE_OK,"oracle executable close");}
 }
 original::backend=nullptr;return compared;
}
static void seed(Backend &b,lie_gpu_graphs *g,uint64_t key){b.key=key;require(lie_gpu_graphs_run(g,key,true,body,&b,true,nullptr)==LIE_OK,"eager seed failed");require(lie_gpu_graphs_run(g,key,true,body,&b,true,nullptr)==LIE_OK,"capture seed failed");}
static void hc_pack_crosses_graph_boundary() {
 Backend backend;
 auto *graphs = open(backend);
 constexpr uint64_t body_key = 1 | (UINT64_C(1) << 16) | (UINT64_C(1) << 33);
 constexpr uint64_t prefix_key = body_key | (UINT64_C(1) << 35);
 for (uint32_t pos : {6141u,6142u,6143u,6144u,6145u,6146u,6271u,6272u}) {
  const bool packed = lie_qwen_hc_up_pack_decode_select(LIE_QWEN_HC_UP_PACK_Q4_6K, true, true, pos);
  for (uint64_t trunk : {body_key,prefix_key}) {
   backend.key = lie_qwen_hc_up_pack_graph_key(trunk, packed);
   const auto before = backend.events.size();
   require(lie_gpu_graphs_run(graphs, backend.key, true, body, &backend, true, nullptr) == LIE_OK,
           "HC pack graph run failed");
   const char first = backend.events[before].first;
   if (pos == 6141 || pos == 6144)
    require(first == 'B', "HC pack transition reused the other eager graph");
   else if (pos == 6142 || pos == 6145)
    require(first == 'C', "HC pack route did not capture separately");
   else
    require(first == 'L', "HC pack route did not replay its captured graph");
  }
 }
 require(info(graphs).executables == 4, "Expected eager and packed variants for prefix and body");
 close(graphs);
}
static bool deeper(void *v,uint64_t key){auto depth=*static_cast<uint32_t*>(v);return (key&(UINT64_C(1)<<32))&&!(key&(UINT64_C(1)<<40))&&(key&0xffffu)>depth+1;}
static void invalidation(){
 Backend b;auto *g=open(b);uint32_t depth=1;
 for(uint64_t key:{UINT64_C(0),UINT64_C(1)<<40,(UINT64_C(1)<<32)|2,(UINT64_C(1)<<32)|4,UINT64_MAX})seed(b,g,key);
 require(info(g).executables==5,"seed count");
 require(lie_gpu_graphs_invalidate(g,deeper,&depth,false,true,nullptr)==LIE_OK,"selective invalidate");
 require(info(g).executables==4&&info(g).warmed==5,"selective rollback lost warm shape or wrong graph");
 b.events.clear();b.key=(UINT64_C(1)<<32)|4;
 require(lie_gpu_graphs_run(g,b.key,true,body,&b,true,nullptr)==LIE_OK,"recapture failed");
 require(b.events.front().first=='C',"trimmed verifier did another eager warmup");
 for(uint32_t round=0;round<64;++round){
  require(lie_gpu_graphs_invalidate(g,nullptr,nullptr,true,true,nullptr)==LIE_OK,"clear shape cache");
  require(info(g).keys==0&&info(g).warmed==0&&info(g).executables==0,"clear lost resources");
  for(uint32_t n=0;n<70;++n){b.key=1000+round*70+n;require(lie_gpu_graphs_run(g,b.key,false,body,&b,true,nullptr)==LIE_OK,"rehash/tombstone reuse");}
 }
 close(g);
}
static void *other_thread(void *v){lie_gpu_graph_info i{};return reinterpret_cast<void*>(uintptr_t(lie_gpu_graphs_inspect(static_cast<lie_gpu_graphs*>(v),&i,nullptr)));}
static void failures(){
 for(char op:{'C','E','I','G','L','D','B'})for(bool partial:{false,true}){
  Backend b;auto *g=open(b);b.key=3;
  require(lie_gpu_graphs_run(g,3,true,body,&b,true,nullptr)==LIE_OK,"failure warm seed");
  b.failure=op;b.end_closed=partial;b.partial_exec=partial;
  require(lie_gpu_graphs_run(g,3,true,body,&b,true,nullptr)==LIE_BACKEND_FAILED,"injected graph fault ignored");
  auto state=info(g);require(state.failed,"failed graph accepts execution");
  size_t events=b.events.size();require(lie_gpu_graphs_run(g,8,false,body,&b,true,nullptr)==LIE_BACKEND_FAILED&&events==b.events.size(),"poisoned owner ran callback");
  if(op=='G')require(state.captured_graphs==1&&state.executables==1,"graph destruction lost partial handles");
  if(op=='I'&&partial)require(state.executables==1,"instantiation lost partial executable");
  b.failure=0;close(g);
 }
 for(char op:{'D','X'}){
  Backend b;auto *g=open(b);seed(b,g,7);
  if(op=='D'){require(lie_gpu_graphs_run(g,7,true,body,&b,false,nullptr)==LIE_OK,"pending replay");}
  b.failure=op;require(lie_gpu_graphs_close(&g,nullptr)==LIE_BACKEND_FAILED&&g,"failed close dropped root");
  require(info(g).closing&&info(g).executables==1,"failed close lost executable");
  b.failure=0;close(g);
 }
 {Backend b;auto *g=open(b);b.key=9;require(lie_gpu_graphs_run(g,9,true,body,&b,true,nullptr)==LIE_OK,"ambiguous capture seed");b.failure='E';b.end_ambiguous=true;require(lie_gpu_graphs_run(g,9,true,body,&b,true,nullptr)==LIE_BACKEND_FAILED&&info(g).capture_open&&info(g).captured_graphs==1,"ambiguous end lost partial handle");void *retained=*b.graphs.begin();b.failure=0;b.end_ambiguous=false;close(g);require(b.graphs.empty()&&!b.capture,"ambiguous end retry leaked graph");(void)retained;}
 {Backend b;auto *g=open(b);seed(b,g,1);b.failure='X';require(lie_gpu_graphs_invalidate(g,nullptr,nullptr,true,true,nullptr)==LIE_BACKEND_FAILED,"vision invalidation ignored destroy failure");require(info(g).warmed==1&&info(g).executables==1,"vision invalidation discarded failed graph");b.failure=0;require(lie_gpu_graphs_invalidate(g,nullptr,nullptr,true,true,nullptr)==LIE_OK,"invalidation retry failed");close(g);}
 {Backend b;auto *g=open(b);b.reenter=true;require(lie_gpu_graphs_run(g,0,false,body,&b,true,nullptr)==LIE_OK,"reentry fixture");pthread_t t;void *rc=nullptr;require(!pthread_create(&t,nullptr,other_thread,g)&&!pthread_join(t,&rc),"thread fixture");require(reinterpret_cast<uintptr_t>(rc)==LIE_WRONG_OWNER,"foreign owner accepted");close(g);}
 {Backend b;auto *g=open(b);b.host_fail=b.host_calls+1;require(lie_gpu_graphs_run(g,1,false,body,&b,true,nullptr)==LIE_RESOURCE_LIMIT&&b.events.empty()&&!info(g).failed,"metadata failure reached body");b.host_fail=0;close(g);}
 {Backend b;auto *g=open(b);seed(b,g,1);for(uint64_t key=2;key<=12;++key){b.key=key;require(lie_gpu_graphs_run(g,key,false,body,&b,true,nullptr)==LIE_OK,"metadata growth seed");}auto before=info(g);size_t events=b.events.size();b.host_fail=b.host_calls+1;require(lie_gpu_graphs_run(g,13,false,body,&b,true,nullptr)==LIE_RESOURCE_LIMIT&&info(g).keys==before.keys&&info(g).executables==1&&b.events.size()==events&&!info(g).failed,"growth failure changed published graphs");b.host_fail=0;b.key=1;require(lie_gpu_graphs_run(g,1,true,body,&b,true,nullptr)==LIE_OK,"growth refusal lost cached executable");close(g);}
 {Backend b;auto *g=open(b);size_t bytes=info(g).metadata_bytes;close(g);auto ops=operations(b);auto opt=options(b);opt.metadata_budget=bytes;require(lie_gpu_graphs_open(3,&b,&ops,&opt,&g,nullptr)==LIE_OK,"exact root budget refused");require(lie_gpu_graphs_run(g,1,false,body,&b,true,nullptr)==LIE_RESOURCE_LIMIT&&b.events.empty(),"shape metadata exceeded budget");close(g);}
 {Backend b;auto ops=operations(b);auto opt=options(b);b.host_fail=1;lie_gpu_graphs *g=nullptr;require(lie_gpu_graphs_open(0,nullptr,&ops,&opt,&g,nullptr)==LIE_RESOURCE_LIMIT&&!g,"open allocation failure");b.host_fail=0;opt.metadata_budget=1;require(lie_gpu_graphs_open(0,nullptr,&ops,&opt,&g,nullptr)==LIE_RESOURCE_LIMIT&&!g,"open budget refusal");}
 {Backend b;auto *g=open(b);selected::Executor exec;selected::Session session{g};require(lie_gpu_graphs_run(g,2,true,body,&b,true,nullptr)==LIE_OK,"exception seed");std::string error;auto throws=[]()->bool{throw std::runtime_error("injected body exception");};require(!exec.Run(session,2,true,throws,&error,true)&&error=="injected body exception"&&!b.capture,"C++ body exception escaped open capture");close(g);}
 {Backend a,b;auto *first=open(a),*second=open(b);seed(a,first,3);seed(b,second,3);close(first);b.key=3;require(lie_gpu_graphs_run(second,3,true,body,&b,true,nullptr)==LIE_OK,"another session destroyed shared graph");close(second);}
 {Backend b;auto *g=open(b);seed(b,g,(UINT64_C(1)<<32)|4);original::backend=&b;selected::Executor exec;selected::Session session{g};session.owner_=&exec;session.rollback_depth_=3;session.rollback_bytes_=768;session.rollback_allocations_={reinterpret_cast<void*>(1),reinterpret_cast<void*>(2),reinterpret_cast<void*>(3)};session.ngram_snapshots_.resize(3);session.linear_.resize(1);session.ple_snapshots_.rows[1]=reinterpret_cast<float*>(2);b.failure='X';std::string error;size_t releases=std::count_if(b.events.begin(),b.events.end(),[](auto p){return p.first=='R';});require(!session.TrimRollback(1,&error)&&session.rollback_depth_==3&&session.rollback_allocations_.size()==3&&session.ple_snapshots_.rows[1]!=nullptr,"failed graph invalidation released rollback rows");require(size_t(std::count_if(b.events.begin(),b.events.end(),[](auto p){return p.first=='R';}))==releases,"rollback free ran after graph failure");b.failure=0;require(session.TrimRollback(1,&error)&&session.rollback_depth_==1&&session.rollback_allocations_.size()==1&&session.ple_snapshots_.rows[1]==nullptr&&session.rollback_bytes_==256,"checked rollback retry lost original row bookkeeping");close(g);original::backend=nullptr;}
}
int main(){try{auto count=oracle();hc_pack_crosses_graph_boundary();invalidation();failures();std::cout<<"original_graph_runs="<<count<<" event_order=true rollback_warmup=true retained_faults=true GPU_execution=false\n";return 0;}catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}}
