// SPDX-License-Identifier: MIT
// CPU fake-device lifetime/order fixture. No HIP, model or numerical execution.
#include "lie/gpu_execution_resources.h"
#include "lie/hip_gpu_resources.hpp"
#include "lie/gpu_graphs.h"
#include <sys/mman.h>
#include <pthread.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>
static void require(bool ok,const char *why){if(!ok)throw std::runtime_error(why);}
struct Entry{lie_gpu_resource_kind kind;size_t bytes;};
struct Backend {
    std::map<void*,Entry> memory;
    std::vector<std::tuple<char,int,size_t>> events;
    std::vector<void*> released;
    size_t host_calls=0,host_live=0,host_fail=0,frees=0,fail_free=0;
    char failure=0;bool partial=false,reenter=false;
    lie_gpu_resources *root=nullptr;
    ~Backend(){if(!memory.empty()||host_live)std::abort();}
    lie_status event(char op,int kind=0,size_t bytes=0){events.emplace_back(op,kind,bytes);return failure==op?LIE_BACKEND_FAILED:LIE_OK;}
};
static lie_status allocate(void *v,const lie_gpu_resource_request *q,void **out,lie_error*){
    auto &b=*static_cast<Backend*>(v);auto rc=b.event('A',q->kind,q->bytes);
    if(b.reenter){lie_gpu_resource_info i{};require(lie_gpu_resources_inspect(b.root,&i,nullptr)==LIE_BACKEND_FAILED,"callback reentry accepted");}
    if(!rc||b.partial){
        void *p=mmap(nullptr,std::max(size_t(1),q->bytes),PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
        require(p!=MAP_FAILED,"fake mapping failed");b.memory.emplace(p,Entry{q->kind,q->bytes});*out=p;
    }
    return rc;
}
static lie_status zero(void *v,lie_gpu_resource_kind kind,void *p,size_t bytes,void*,bool async,lie_error*){
    auto &b=*static_cast<Backend*>(v);bool found=false;
    for(auto &[base,n]:b.memory)if(kind==n.kind&&uintptr_t(p)>=uintptr_t(base)&&uintptr_t(p)-uintptr_t(base)<=n.bytes&&bytes<=n.bytes-(uintptr_t(p)-uintptr_t(base)))found=true;
    require(found,"zero outside allocation");return b.event(async?'Q':'Z',kind,bytes);
}
static lie_status release(void *v,lie_gpu_resource_kind kind,void *p,lie_error*){
    auto &b=*static_cast<Backend*>(v);auto it=b.memory.find(p);
    require(it!=b.memory.end()&&it->second.kind==kind,"duplicate/foreign resource release");
    auto rc=b.event('F',kind,it->second.bytes);
    if(++b.frees==b.fail_free)rc=LIE_BACKEND_FAILED;
    if(!rc){require(!munmap(p,std::max(size_t(1),it->second.bytes)),"unmap failed");b.released.push_back(p);b.memory.erase(it);}return rc;
}
static lie_status drain(void *v,void*,lie_error*){return static_cast<Backend*>(v)->event('D');}
static void *host_allocate(void *v,size_t bytes){auto &b=*static_cast<Backend*>(v);if(++b.host_calls==b.host_fail)return nullptr;void *p=std::malloc(bytes);if(p)++b.host_live;return p;}
static void host_release(void *v,void *p){auto &b=*static_cast<Backend*>(v);if(p){require(b.host_live>0,"host allocation underflow");--b.host_live;std::free(p);}}
static lie_gpu_resource_operations operations(Backend &b){return {&b,allocate,zero,release,drain};}
static lie_gpu_resource_options options(Backend &b){return {LIE_GPU_RESOURCES_ABI,sizeof(lie_gpu_resource_options),0,0,0,{&b,host_allocate,host_release}};}
static lie_gpu_resources *open(Backend &b){auto ops=operations(b);auto opt=options(b);lie_gpu_resources *r=nullptr;require(lie_gpu_resources_open(3,nullptr,&ops,&opt,&r,nullptr)==LIE_OK,"open failed");b.root=r;return r;}
static lie_gpu_resource_info info(lie_gpu_resources *r){lie_gpu_resource_info i{};require(lie_gpu_resources_inspect(r,&i,nullptr)==LIE_OK,"inspect failed");return i;}
static void close(lie_gpu_resources *&r){require(lie_gpu_resources_close(&r,nullptr)==LIE_OK&&!r,"close failed");}
static void *take(lie_gpu_resources *r,lie_gpu_resource_kind kind,size_t bytes,uint32_t order=100,uint32_t flags=0){lie_gpu_resource_request q{kind,bytes,flags,order,false};void *p=nullptr;require(lie_gpu_resources_take(r,&q,&p,nullptr)==LIE_OK,"take failed");return p;}
namespace original {
inline Backend *active=nullptr;
static constexpr int hipSuccess=0;
static void AssignError(std::string *out,const std::string &s){if(out)*out=s;}
static int hipMalloc(void **out,size_t bytes){lie_gpu_resource_request q{LIE_GPU_DEVICE,bytes,0,0,false};return allocate(active,&q,out,nullptr);}
static int hipMemset(void *p,int value,size_t bytes){require(value==0,"nonzero fill");return zero(active,LIE_GPU_DEVICE,p,bytes,nullptr,false,nullptr);}
#include "reference/gpu_resources_original.inc"
}
static size_t oracle(){
    size_t cases=0;
    for(size_t round=0;round<64;++round){
        Backend a,b;original::active=&a;std::vector<void*> prior;auto *r=open(b);size_t old_bytes=0,new_bytes=0;
        for(size_t n=0;n<17;++n){
            size_t count=n?round*97+n*13:0;std::string error;
            auto *p=original::Alloc<uint32_t>(prior,count,&error,&old_bytes);void *q=nullptr;size_t bytes=0;
            require(lie_gpu_resources_array(r,count,sizeof(uint32_t),100,&q,&bytes,nullptr)==LIE_OK,"array failed");new_bytes+=bytes;
            require(p&&q&&old_bytes==new_bytes&&info(r).device_bytes==new_bytes,"original byte policy changed");++cases;
        }
        require(a.events==b.events,"original allocation/zero call order changed");
        for(auto *p:prior)require(release(&a,LIE_GPU_DEVICE,p,nullptr)==LIE_OK,"oracle cleanup failed");
        close(r);
        // C17 adds a concrete queue drain before the identical FIFO free list.
        auto events=b.events;events.erase(events.begin()+34);require(a.events==events,"successful free order changed");
    }
    original::active=nullptr;return cases;
}
static void *wrong_thread(void *p){lie_gpu_resource_info i{};return reinterpret_cast<void*>(uintptr_t(lie_gpu_resources_inspect(static_cast<lie_gpu_resources*>(p),&i,nullptr)));}
static void faults(){
    Backend b;auto *r=open(b);void *saved=reinterpret_cast<void*>(uintptr_t(7));void *p=saved;size_t actual=99;
    require(lie_gpu_resources_array(r,SIZE_MAX,2,100,&p,&actual,nullptr)==LIE_RESOURCE_LIMIT&&p==saved&&actual==99&&b.events.empty(),"overflow reached backend/changed output");
    require(lie_gpu_resources_array(r,1,0,100,&p,&actual,nullptr)==LIE_RESOURCE_LIMIT&&b.events.empty(),"empty element accepted");
    lie_gpu_resource_request invalid{LIE_GPU_STREAM,8,0,0,false};
    require(lie_gpu_resources_take(r,&invalid,&p,nullptr)==LIE_INVALID&&p==saved&&b.events.empty(),"invalid resource reached backend");
    pthread_t t;void *result=nullptr;require(!pthread_create(&t,nullptr,wrong_thread,r)&&!pthread_join(t,&result),"thread setup failed");require(uintptr_t(result)==LIE_WRONG_OWNER,"foreign creator accepted");
    b.reenter=true;p=take(r,LIE_GPU_DEVICE,128);b.reenter=false;
    auto *inside=static_cast<char*>(p)+120;
    require(lie_gpu_resources_zero(r,inside,9,nullptr)==LIE_INVALID,"overflowing span zero accepted");
    require(lie_gpu_resources_zero(r,inside,8,nullptr)==LIE_OK,"owned tail zero refused");
    require(lie_gpu_resources_zero_async(r,p,128,&b,nullptr)==LIE_INVALID,"wrong async queue accepted");
    require(lie_gpu_resources_zero_async(r,p,128,nullptr,nullptr)==LIE_OK,"bound async queue refused");
    require(lie_gpu_resources_release(r,saved,false,nullptr)==LIE_INVALID,"foreign free accepted");
    require(lie_gpu_resources_release(r,nullptr,false,nullptr)==LIE_OK,"null free refused");
    close(r);
    for(char fault:{'A','Z'})for(bool partial:{false,true}){
        r=open(b);b.failure=fault;b.partial=partial;p=saved;actual=99;
        require(lie_gpu_resources_array(r,8,4,100,&p,&actual,nullptr)==LIE_BACKEND_FAILED&&p==saved&&actual==99,"failed take published pointer");
        auto i=info(r);require(i.failed&&i.failed_requests==1,"failed creation not reported");
        require(i.resources==(fault=='Z'||partial?1:0),"partial allocation lost");
        size_t events=b.events.size();require(lie_gpu_resources_array(r,8,4,100,&p,&actual,nullptr)==LIE_BACKEND_FAILED&&events==b.events.size(),"poisoned owner accepts allocation");
        b.failure=0;b.partial=false;close(r);
    }
    r=open(b);p=take(r,LIE_GPU_PINNED,64,1,LIE_GPU_RESOURCE_MAPPED);void *q=take(r,LIE_GPU_DEVICE,128);
    b.failure='D';require(lie_gpu_resources_close(&r,nullptr)==LIE_BACKEND_FAILED&&r&&info(r).resources==2,"drain failure lost owner");
    b.failure='F';require(lie_gpu_resources_close(&r,nullptr)==LIE_BACKEND_FAILED&&r&&info(r).resources==2&&info(r).drained,"free failure lost owner");
    b.failure=0;require(lie_gpu_resources_release(r,p,false,nullptr)==LIE_OK,"failed free retry refused");
    require(lie_gpu_resources_release(r,q,false,nullptr)==LIE_OK,"remaining free refused");close(r);
    // Failure after an earlier successful group must not release it twice.
    r=open(b);p=take(r,LIE_GPU_DEVICE,128,0);q=take(r,LIE_GPU_EVENT,0,400);
    require(lie_gpu_resources_release(r,p,false,nullptr)==LIE_OK,"partial setup free");b.failure='F';
    require(lie_gpu_resources_close(&r,nullptr)==LIE_BACKEND_FAILED&&info(r).resources==1&&b.memory.contains(q),"retained event missing");b.failure=0;close(r);
    r=open(b);p=take(r,LIE_GPU_DEVICE,64,100);q=take(r,LIE_GPU_DEVICE,128,100);
    b.fail_free=b.frees+2;
    require(lie_gpu_resources_close(&r,nullptr)==LIE_BACKEND_FAILED&&info(r).resources==1&&!b.memory.contains(p)&&b.memory.contains(q),"partial FIFO close lost retained allocation");
    b.fail_free=0;close(r);
}
static void budgets(){
    for(size_t at:{size_t(1),size_t(2),size_t(3)}){
        Backend b;b.host_fail=at;auto ops=operations(b);auto opt=options(b);lie_gpu_resources *r=nullptr;
        auto rc=lie_gpu_resources_open(0,nullptr,&ops,&opt,&r,nullptr);
        if(at==1){require(rc==LIE_RESOURCE_LIMIT&&!r,"root allocation failure");continue;}
        require(rc==LIE_OK,"metadata setup");void *p=nullptr;
        require(lie_gpu_resources_array(r,8,4,100,&p,nullptr,nullptr)==LIE_RESOURCE_LIMIT&&!p&&b.events.empty(),"metadata refusal reached backend");
        b.host_fail=0;close(r);
    }
    Backend b;auto *r=open(b);auto root_bytes=info(r).metadata_bytes;close(r);
    auto ops=operations(b);auto opt=options(b);opt.metadata_budget=root_bytes;
    require(lie_gpu_resources_open(0,nullptr,&ops,&opt,&r,nullptr)==LIE_OK,"metadata budget root");void *p=nullptr;
    require(lie_gpu_resources_array(r,1,1,100,&p,nullptr,nullptr)==LIE_RESOURCE_LIMIT&&b.events.empty(),"metadata budget exceeded");close(r);
    opt.metadata_budget=0;opt.device_budget=64;opt.pinned_budget=32;
    require(lie_gpu_resources_open(0,nullptr,&ops,&opt,&r,nullptr)==LIE_OK,"byte budget root");
    take(r,LIE_GPU_DEVICE,64);take(r,LIE_GPU_PINNED,32);
    size_t events=b.events.size();lie_gpu_resource_request q{LIE_GPU_PINNED,1,0,0,false};
    require(lie_gpu_resources_take(r,&q,&p,nullptr)==LIE_RESOURCE_LIMIT&&events==b.events.size(),"pinned budget exceeded");
    require(lie_gpu_resources_array(r,1,1,100,&p,nullptr,nullptr)==LIE_RESOURCE_LIMIT&&events==b.events.size(),"device budget exceeded");
    take(r,LIE_GPU_EVENT,0,400);close(r);
}
static void order(){
    Backend b;auto *r=open(b);
    void *stream=take(r,LIE_GPU_STREAM,0,500);
    require(lie_gpu_resources_bind_stream(r,stream,nullptr)==LIE_OK,"stream bind");
    require(lie_gpu_resources_bind_stream(r,&b,nullptr)==LIE_INVALID,"stream rebind");
    std::vector<void*> expected;
    void *event=take(r,LIE_GPU_EVENT,0,400,LIE_GPU_RESOURCE_DISABLE_TIMING);
    void *static_a=take(r,LIE_GPU_DEVICE,64,100),*static_b=take(r,LIE_GPU_DEVICE,128,100);
    void *pinned=take(r,LIE_GPU_PINNED,64,200);
    void *batch=take(r,LIE_GPU_DEVICE,64,0),*mapped=take(r,LIE_GPU_PINNED,128,1,LIE_GPU_RESOURCE_MAPPED);
    expected={batch,mapped,static_a,static_b,pinned,event,stream};
    close(r);require(b.released==expected,"explicit executor release order differs");
}
struct MatrixContext{Backend *backend;};
static lie_status matrix_open(void *v,void *stream,lie_error*){static_cast<MatrixContext*>(v)->backend=static_cast<Backend*>(stream);return LIE_OK;}
static lie_status matrix_make(void*,void*,const lie_matrix_plan*,lie_error*){return LIE_OK;}
static lie_status matrix_run(void*,void*,const lie_matrix_plan*,const void*,const void*,float*,lie_error*){return LIE_OK;}
static lie_status matrix_plan_close(void*,void*,lie_error*){return LIE_OK;}
static lie_status matrix_close(void *v,lie_error*){return static_cast<MatrixContext*>(v)->backend->event('M');}
static lie_status scratch_select(void *v,uint32_t,lie_error*){return static_cast<Backend*>(v)->event('S');}
static lie_status scratch_drain(void *v,uint32_t,lie_error*){return static_cast<Backend*>(v)->event('T');}
static lie_status scratch_allocate(void *v,size_t bytes,void **out,lie_error *e){lie_gpu_resource_request q{LIE_GPU_DEVICE,bytes,0,0,false};return allocate(v,&q,out,e);}
static lie_status scratch_release(void *v,void *p,lie_error *e){auto &b=*static_cast<Backend*>(v);auto rc=b.event('P');return rc?rc:release(v,LIE_GPU_DEVICE,p,e);}
static void composer(){
    Backend b;auto *r=open(b);take(r,LIE_GPU_PINNED,64);
    lie_matrix_operations ops{sizeof(MatrixContext),1,alignof(MatrixContext),1,matrix_open,matrix_make,matrix_run,matrix_plan_close,matrix_close};
    lie_matrix_runtime_options opt{LIE_MATRIX_RUNTIME_ABI,sizeof(lie_matrix_runtime_options),0,{&b,host_allocate,host_release}};
    lie_matrix_runtime *m=nullptr;require(lie_matrix_runtime_open(&ops,&b,&opt,&m,nullptr)==LIE_OK,"matrix root setup");
    lie_gpu_scratch_operations sops{&b,scratch_select,scratch_drain,scratch_allocate,scratch_release};
    lie_gpu_scratch_options sopt{LIE_GPU_SCRATCH_ABI,sizeof(lie_gpu_scratch_options),0,{&b,host_allocate,host_release}};
    lie_gpu_scratch *s=nullptr;require(lie_gpu_scratch_open(3,nullptr,&sops,&sopt,&s,nullptr)==LIE_OK,"scratch root setup");
    void *loan=nullptr;require(lie_gpu_scratch_take(s,1,&loan,nullptr,nullptr)==LIE_OK&&lie_gpu_scratch_release(s,loan,nullptr)==LIE_OK,"scratch setup loan");
    b.events.clear();b.failure='M';
    require(lie_gpu_execution_resources_close(&r,&m,&s,nullptr)==LIE_BACKEND_FAILED&&r&&m&&s,"matrix failure loses roots");
    require(b.events.size()==2&&std::get<0>(b.events[0])=='D'&&std::get<0>(b.events[1])=='M',"children freed before matrix retirement");
    b.failure='P';require(lie_gpu_execution_resources_close(&r,&m,&s,nullptr)==LIE_BACKEND_FAILED&&r&&!m&&s,"scratch failure loses roots");
    require(info(r).resources==1&&info(r).closing,"memory freed before scratch retirement");
    b.failure=0;require(lie_gpu_execution_resources_close(&r,&m,&s,nullptr)==LIE_OK&&!r&&!m&&!s,"composer retry failed");
    require(std::count_if(b.events.begin(),b.events.end(),[](auto e){return std::get<0>(e)=='D';})==1,"allocation queue redrained after completed retirement");
    require(lie_gpu_execution_resources_close(&r,&m,&s,nullptr)==LIE_OK,"composer null close not idempotent");
}
namespace selected {
namespace core {enum class SessionMode{kAutoregressive};}
struct Rows{float *rows[7]{};};
struct Linear{Rows conv_snapshots,state_snapshots;};
struct Executor{size_t SessionBytes(core::SessionMode,uint32_t,uint32_t depth)const{return 1024+depth*64;}};
// This fixture isolates the real caller's two independent dependencies:
// selected graph retirement predicate and checked C17 device-row release.
inline bool graph_failure=false;inline size_t invalidations=0;
static bool InvalidateGraphs(lie_gpu_graphs*,lie_gpu_graph_key_filter filter,void *context,bool clear,bool drain,std::string*){
    ++invalidations;require(!clear&&drain,"rollback changed warmup/drain policy");
    require(filter(context,(uint64_t(1)<<32)|3)&&!filter(context,(uint64_t(1)<<40)|(uint64_t(1)<<32)|3)&&!filter(context,3),"rollback key predicate changed");
    return !graph_failure;
}
struct Session{
    Executor *owner_=nullptr;lie_gpu_resources *resources_=nullptr;lie_gpu_graphs *graphs_=nullptr;
    uint32_t rollback_depth_=0,max_context_=8192;size_t rollback_bytes_=0;
    Rows rollback_allocations_,ple_snapshots_;std::vector<Linear> linear_;
    std::vector<int> ngram_snapshots_;
    bool TrimRollback(uint32_t,std::string*);
};
#include "reference/gpu_resources_trim_adapter.inc"
}
static void rollback(){
    Backend b;auto *r=open(b);selected::Executor e;selected::Session s;s.owner_=&e;s.resources_=r;
    s.rollback_depth_=2;s.rollback_bytes_=128;s.ngram_snapshots_.resize(2);s.linear_.resize(1);
    for(size_t row=0;row<2;++row){auto *p=static_cast<float*>(take(r,LIE_GPU_DEVICE,64,0));s.rollback_allocations_.rows[row]=p;s.ple_snapshots_.rows[row]=p;s.linear_[0].conv_snapshots.rows[row]=p;s.linear_[0].state_snapshots.rows[row]=p;}
    std::string error;selected::graph_failure=true;size_t events=b.events.size();
    require(!s.TrimRollback(0,&error)&&b.events.size()==events&&s.rollback_depth_==2,"graph failure releases a captured row");
    selected::graph_failure=false;b.fail_free=b.frees+2;
    require(!s.TrimRollback(0,&error)&&!s.rollback_allocations_.rows[0]&&!s.linear_[0].state_snapshots.rows[0]&&s.rollback_allocations_.rows[1]&&s.linear_[0].state_snapshots.rows[1]&&s.rollback_depth_==2,"partial row release loses ownership/bookkeeping");
    b.fail_free=0;require(s.TrimRollback(0,&error)&&s.rollback_depth_==0&&!s.rollback_bytes_&&s.ngram_snapshots_.empty(),"row close retry failed");
    require(!s.rollback_allocations_.rows[0]&&!s.rollback_allocations_.rows[1]&&!s.linear_[0].state_snapshots.rows[1]&&!s.ple_snapshots_.rows[1]&&b.memory.empty(),"retired rows still published");close(r);
}
int main(){try{auto n=oracle();faults();budgets();order();composer();rollback();std::cout<<"Original allocation comparisons: "<<n<<"; retained resource/composed close/actual rollback fixtures passed. CPU only.\n";return 0;}catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}}
