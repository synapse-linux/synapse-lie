// SPDX-License-Identifier: MIT
// CPU fake-device oracle/lifetime fixture only. No HIP, kernel or model run.
#include "lie/gpu_scratch.h"
#include <sys/mman.h>
#include <pthread.h>
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
static void require(bool ok,const char *what) { if(!ok) throw std::runtime_error(what); }
struct Backend {
    std::map<void*,size_t> memory;
    std::vector<std::pair<char,size_t>> events;
    size_t host_live=0,host_calls=0,host_fail=0;
    bool fail_select=false,fail_drain=false,fail_allocate=false,fail_release=false;
    bool reenter=false;
    lie_gpu_scratch *owner=nullptr;
    ~Backend(){require(memory.empty()&&host_live==0,"fake resources leaked");}
};
static lie_status select_device(void *v,uint32_t dev,lie_error*) {
    auto &b=*static_cast<Backend*>(v);b.events.emplace_back('S',dev);
    if(b.reenter){lie_gpu_scratch_info info{};require(lie_gpu_scratch_inspect(b.owner,&info,nullptr)==LIE_BACKEND_FAILED,"callback reentry accepted");}
    return b.fail_select?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_status drain(void *v,uint32_t dev,lie_error*) {
    auto &b=*static_cast<Backend*>(v);b.events.emplace_back('D',dev);
    return b.fail_drain?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_status device_allocate(void *v,size_t n,void **out,lie_error*) {
    auto &b=*static_cast<Backend*>(v);b.events.emplace_back('A',n);
    if(b.fail_allocate)return LIE_BACKEND_FAILED;
    // Reserve address space without resident payload pages or any host forward.
    void *p=mmap(nullptr,n,PROT_NONE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
    require(p!=MAP_FAILED,"fake virtual allocation failed");b.memory.emplace(p,n);*out=p;return LIE_OK;
}
static lie_status device_release(void *v,void *p,lie_error*) {
    auto &b=*static_cast<Backend*>(v);b.events.emplace_back('F',0);
    if(b.fail_release)return LIE_BACKEND_FAILED;
    auto found=b.memory.find(p);require(found!=b.memory.end(),"unknown fake allocation released");
    require(!munmap(p,found->second),"fake virtual release failed");b.memory.erase(found);return LIE_OK;
}
static void *host_allocate(void *v,size_t n) {
    auto &b=*static_cast<Backend*>(v);if(++b.host_calls==b.host_fail)return nullptr;
    void *p=std::malloc(n);if(p)++b.host_live;return p;
}
static void host_release(void *v,void *p) {
    auto &b=*static_cast<Backend*>(v);if(p){require(b.host_live>0,"duplicate host release");--b.host_live;std::free(p);}
}
static lie_gpu_scratch_options options(Backend &b) {
    return {LIE_GPU_SCRATCH_ABI,sizeof(lie_gpu_scratch_options),0,{&b,host_allocate,host_release}};
}
static lie_gpu_scratch_operations operations(Backend &b) {
    return {&b,select_device,drain,device_allocate,device_release};
}
static lie_gpu_scratch *open(Backend &b,uint32_t device=3,void *stream=nullptr) {
    auto ops=operations(b);auto opt=options(b);lie_gpu_scratch *p=nullptr;
    require(lie_gpu_scratch_open(device,stream,&ops,&opt,&p,nullptr)==LIE_OK,"scratch open failed");b.owner=p;return p;
}
namespace original {
using std::size_t;
inline Backend *active=nullptr;
struct ggml_hip_pool {virtual ~ggml_hip_pool()=default;virtual void *alloc(size_t,size_t*)=0;virtual void free(void*,size_t)=0;};
static void ggml_hip_set_device(int dev){require(select_device(active,dev,nullptr)==LIE_OK,"original select failed");}
static int hipDeviceSynchronize(){return static_cast<int>(drain(active,3,nullptr));}
static int hipMalloc(void **p,size_t n){return static_cast<int>(device_allocate(active,n,p,nullptr));}
static int hipFree(void *p){return static_cast<int>(device_release(active,p,nullptr));}
#define HIP_CHECK(expr) require((expr)==0,"original fake allocation failed")
#include "reference/gpu_scratch_original.inc"
#undef HIP_CHECK
}
static size_t oracle() {
    Backend before,after;original::active=&before;size_t cases=0;
    {
        original::qfn_stack_pool old(3);auto *p=open(after);
        for(size_t round=0;round<128;++round){
            std::vector<void*> old_ptr,new_ptr;
            for(size_t i=0;i<1+round%16;++i){
                const size_t bytes=1+(round*7919+i*65537)%131073;size_t a=0,b=0;void *next=nullptr;
                void *prior=old.alloc(bytes,&a);
                require(lie_gpu_scratch_take(p,bytes,&next,&b,nullptr)==LIE_OK,"owned take failed");
                require(a==b,"allocation alignment changed");
                auto base=reinterpret_cast<uintptr_t>(after.memory.begin()->first);
                require(reinterpret_cast<uintptr_t>(prior)-reinterpret_cast<uintptr_t>(old.base)==reinterpret_cast<uintptr_t>(next)-base,"allocation offset changed");
                old_ptr.push_back(prior);new_ptr.push_back(next);++cases;
                lie_gpu_scratch_info info{};require(lie_gpu_scratch_inspect(p,&info,nullptr)==LIE_OK,"inspect failed");
                require(info.capacity==old.capacity&&info.used==old.top&&info.loans==old.live.size(),"original arena state differs");
            }
            while(!old_ptr.empty()){
                old.free(old_ptr.back(),123);require(lie_gpu_scratch_release(p,new_ptr.back(),nullptr)==LIE_OK,"LIFO release failed");
                old_ptr.pop_back();new_ptr.pop_back();
            }
        }
        for(size_t bytes:{size_t(1),LIE_GPU_SCRATCH_INITIAL_BYTES+1}){
            size_t actual=0;void *next=nullptr;void *prior=old.alloc(bytes,&actual);
            require(lie_gpu_scratch_take(p,bytes,&next,nullptr,nullptr)==LIE_OK,"growth failed");
            old.free(prior,0);require(lie_gpu_scratch_release(p,next,nullptr)==LIE_OK,"growth release failed");++cases;
        }
        require(before.events==after.events,"original select/drain/free/allocate order changed");
        require(lie_gpu_scratch_close(&p,nullptr)==LIE_OK&&!p,"owner close failed");
    }
    original::active=nullptr;return cases;
}
static void *wrong_thread(void *v) {
    lie_gpu_scratch_info info{};return reinterpret_cast<void*>(static_cast<uintptr_t>(lie_gpu_scratch_inspect(static_cast<lie_gpu_scratch*>(v),&info,nullptr)));
}
static void failures() {
    Backend b;auto *p=open(b);void *x=nullptr,*y=nullptr;size_t actual=0;
    require(lie_gpu_scratch_bind(p,3,nullptr,nullptr)==LIE_OK,"root binding refused");
    require(lie_gpu_scratch_bind(p,2,nullptr,nullptr)==LIE_INVALID,"wrong device accepted");
    require(lie_gpu_scratch_bind(p,3,&b,nullptr)==LIE_INVALID,"wrong stream accepted");
    pthread_t thread;void *rc=nullptr;require(!pthread_create(&thread,nullptr,wrong_thread,p)&&!pthread_join(thread,&rc),"thread fixture failed");
    require(reinterpret_cast<uintptr_t>(rc)==LIE_WRONG_OWNER,"wrong owner accepted");
    void *saved=reinterpret_cast<void*>(uintptr_t(7));x=saved;actual=99;
    require(lie_gpu_scratch_take(p,0,&x,&actual,nullptr)==LIE_INVALID&&x==saved&&actual==99,"zero allocation mutation");
    require(lie_gpu_scratch_take(p,SIZE_MAX,&x,&actual,nullptr)==LIE_INVALID&&x==saved&&actual==99,"overflow mutation");
    require(b.events.empty(),"invalid request reached device");
    b.fail_select=true;require(lie_gpu_scratch_take(p,1,&x,&actual,nullptr)==LIE_BACKEND_FAILED&&x==saved,"select failure lost output");b.fail_select=false;
    b.fail_drain=true;require(lie_gpu_scratch_take(p,1,&x,&actual,nullptr)==LIE_BACKEND_FAILED&&x==saved,"drain failure lost output");b.fail_drain=false;
    b.fail_allocate=true;require(lie_gpu_scratch_take(p,1,&x,&actual,nullptr)==LIE_BACKEND_FAILED&&x==saved,"allocation failure lost output");b.fail_allocate=false;
    b.reenter=true;require(lie_gpu_scratch_take(p,1,&x,&actual,nullptr)==LIE_OK,"callback reentry fixture");b.reenter=false;
    require(lie_gpu_scratch_take(p,257,&y,nullptr,nullptr)==LIE_OK,"second loan failed");
    require(lie_gpu_scratch_release(p,x,nullptr)==LIE_INVALID,"non-LIFO release accepted");
    void *z=saved;require(lie_gpu_scratch_take(p,LIE_GPU_SCRATCH_INITIAL_BYTES+1,&z,nullptr,nullptr)==LIE_RESOURCE_LIMIT&&z==saved,"live growth accepted");
    require(lie_gpu_scratch_close(&p,nullptr)==LIE_BACKEND_FAILED&&p,"live close discarded owner");
    require(lie_gpu_scratch_take(p,1,&z,nullptr,nullptr)==LIE_INVALID&&z==saved,"closing owner accepts work");
    require(lie_gpu_scratch_release(p,y,nullptr)==LIE_OK&&lie_gpu_scratch_release(p,x,nullptr)==LIE_OK,"retiring loans failed");
    b.fail_drain=true;require(lie_gpu_scratch_close(&p,nullptr)==LIE_BACKEND_FAILED&&p,"failed close drain discarded owner");b.fail_drain=false;
    b.fail_release=true;require(lie_gpu_scratch_close(&p,nullptr)==LIE_BACKEND_FAILED&&p,"failed release discarded owner");b.fail_release=false;
    require(lie_gpu_scratch_close(&p,nullptr)==LIE_OK&&!p,"close retry failed");
    // Growth failures retain the still-owned arena, or an empty reusable root.
    p=open(b);require(lie_gpu_scratch_take(p,1,&x,nullptr,nullptr)==LIE_OK,"growth setup");require(lie_gpu_scratch_release(p,x,nullptr)==LIE_OK,"growth release");
    b.fail_release=true;require(lie_gpu_scratch_take(p,LIE_GPU_SCRATCH_INITIAL_BYTES+1,&z,nullptr,nullptr)==LIE_BACKEND_FAILED&&z==saved,"failed growth free lost root");b.fail_release=false;
    b.fail_allocate=true;require(lie_gpu_scratch_take(p,LIE_GPU_SCRATCH_INITIAL_BYTES+1,&z,nullptr,nullptr)==LIE_BACKEND_FAILED&&z==saved,"failed replacement allocation");b.fail_allocate=false;
    lie_gpu_scratch_info info{};require(lie_gpu_scratch_inspect(p,&info,nullptr)==LIE_OK&&info.capacity==0&&!info.loans&&!info.used,"partial growth state inconsistent");
    require(lie_gpu_scratch_take(p,1,&x,nullptr,nullptr)==LIE_OK&&lie_gpu_scratch_release(p,x,nullptr)==LIE_OK,"growth retry failed");
    require(lie_gpu_scratch_close(&p,nullptr)==LIE_OK,"growth root close");
    for(size_t at:{size_t(1),size_t(2),size_t(3)}){
        b.host_calls=0;b.host_fail=at;auto ops=operations(b);auto opt=options(b);p=nullptr;
        auto status=lie_gpu_scratch_open(3,nullptr,&ops,&opt,&p,nullptr);
        if(at==1){require(status==LIE_RESOURCE_LIMIT&&!p,"metadata open failure");continue;}
        require(status==LIE_OK,"metadata setup");require(lie_gpu_scratch_take(p,1,&x,nullptr,nullptr)==(at==2?LIE_RESOURCE_LIMIT:LIE_OK),"metadata take failure");
        if(at==3){z=saved;require(lie_gpu_scratch_take(p,1,&z,nullptr,nullptr)==LIE_RESOURCE_LIMIT&&z==saved,"metadata grow failure");require(lie_gpu_scratch_release(p,x,nullptr)==LIE_OK,"metadata release");}
        b.host_fail=0;require(lie_gpu_scratch_close(&p,nullptr)==LIE_OK,"metadata failure cleanup");
    }
    p=open(b);require(lie_gpu_scratch_inspect(p,&info,nullptr)==LIE_OK,"budget inspect");size_t budget=info.metadata_bytes;require(lie_gpu_scratch_close(&p,nullptr)==LIE_OK,"budget setup close");
    auto ops=operations(b);auto opt=options(b);opt.metadata_budget=budget;
    require(lie_gpu_scratch_open(3,nullptr,&ops,&opt,&p,nullptr)==LIE_OK,"budget root refused");
    x=saved;require(lie_gpu_scratch_take(p,1,&x,nullptr,nullptr)==LIE_RESOURCE_LIMIT&&x==saved,"metadata budget exceeded");
    require(lie_gpu_scratch_close(&p,nullptr)==LIE_OK,"budget close");
    // Independent roots cannot share their loans or stream identities.
    Backend second;auto *a=open(b,3,&b);auto *c=open(second,3,&second);
    require(lie_gpu_scratch_take(a,1,&x,nullptr,nullptr)==LIE_OK&&lie_gpu_scratch_take(c,1,&y,nullptr,nullptr)==LIE_OK,"independent contexts");
    require(x!=y&&lie_gpu_scratch_release(c,x,nullptr)==LIE_INVALID,"foreign loan accepted");
    require(lie_gpu_scratch_release(a,x,nullptr)==LIE_OK&&lie_gpu_scratch_release(c,y,nullptr)==LIE_OK,"independent release");
    require(lie_gpu_scratch_close(&a,nullptr)==LIE_OK&&lie_gpu_scratch_close(&c,nullptr)==LIE_OK,"independent close");
}
int main(){try{size_t count=oracle();failures();std::printf("CPU fake-device scratch: %zu original allocation comparisons; ownership/failure/retry checks passed; no GPU execution\n",count);return 0;}catch(const std::exception &e){std::fprintf(stderr,"%s\n",e.what());return 1;}}
