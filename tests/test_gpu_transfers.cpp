// SPDX-License-Identifier: MIT
// Actual SDK leaves linked to deferred CPU fake copies. NOT-INFERENCE.
#include "lie/hip_vision_resources.hpp"
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <thread>
#include <tuple>
#include <vector>
struct FakeBlas { void *stream=nullptr; };
struct Copy {void *dst;const void *src;size_t bytes;void *stream;};
struct SDK {
  std::map<void*,char> live;
  std::vector<char> events;
  std::vector<Copy> queued;
  char failure=0;
  bool partial=false,reenter=false;
  lie_gpu_transfers *transfers=nullptr;
  unsigned stream_flags=0;
  ~SDK(){assert(live.empty()&&queued.empty());}
  int event(char c){events.push_back(c);return failure==c?7:0;}
  int take(void **out,size_t bytes,char kind){
    int rc=event(kind);
    if(!rc||partial){*out=std::malloc(std::max(bytes,sizeof(FakeBlas)));assert(*out);live[*out]=kind;}
    return rc;
  }
  int drop(void *p,char kind){assert(live.count(p));int rc=event(kind);if(!rc){std::free(p);live.erase(p);}return rc;}
};
static SDK *sdk;
const char *hipGetErrorString(hipError_t rc){return rc?"fake asynchronous device failure":"success";}
hipError_t hipGetDevice(int *p){*p=3;return sdk->event('G');}
hipError_t hipMalloc(void **p,size_t n){return sdk->take(p,n,'A');}
hipError_t hipHostMalloc(void **p,size_t n,unsigned){return sdk->take(p,n,'P');}
hipError_t hipStreamCreate(hipStream_t *p){sdk->stream_flags=0;return sdk->take(p,1,'Q');}
hipError_t hipStreamCreateWithFlags(hipStream_t *p,unsigned flags){sdk->stream_flags=flags;return sdk->take(p,1,'Q');}
hipError_t hipEventCreateWithFlags(hipEvent_t *p,unsigned){return sdk->take(p,1,'E');}
hipError_t hipMemset(void *p,int v,size_t n){std::memset(p,v,n);return sdk->event('Z');}
hipError_t hipMemsetAsync(void *p,int v,size_t n,hipStream_t){return hipMemset(p,v,n);}
hipError_t hipFree(void *p){return sdk->drop(p,'a');}
hipError_t hipHostFree(void *p){return sdk->drop(p,'p');}
hipError_t hipStreamDestroy(hipStream_t p){return sdk->drop(p,'q');}
hipError_t hipEventDestroy(hipEvent_t p){return sdk->drop(p,'e');}
hipError_t hipStreamSynchronize(hipStream_t stream){
  int rc=sdk->event('S');if(rc)return rc;
  for(auto i=sdk->queued.begin();i!=sdk->queued.end();){
    if(i->stream==stream){std::memcpy(i->dst,i->src,i->bytes);i=sdk->queued.erase(i);}else ++i;
  }
  return 0;
}
hipError_t hipDeviceSynchronize(){assert(sdk->queued.empty());return sdk->event('D');}
hipError_t hipMemcpyAsync(void *dst,const void *src,size_t n,hipMemcpyKind,hipStream_t stream){
  if(sdk->reenter){lie_gpu_transfer_info info{};assert(lie_gpu_transfers_inspect(sdk->transfers,&info,nullptr)==LIE_BACKEND_FAILED);}
  sdk->queued.push_back({dst,src,n,stream});return sdk->event('C');
}
hipblasStatus_t hipblasCreate(hipblasHandle_t *p){void *v=nullptr;int rc=sdk->take(&v,sizeof(FakeBlas),'B');if(v){*p=static_cast<FakeBlas*>(v);(*p)->stream=nullptr;}return rc;}
hipblasStatus_t hipblasDestroy(hipblasHandle_t p){return sdk->drop(p,'b');}
hipblasStatus_t hipblasSetStream(hipblasHandle_t p,void *stream){assert(sdk->live.at(p)=='B');p->stream=stream;return sdk->event('L');}
static size_t events(char c){return static_cast<size_t>(std::count(sdk->events.begin(),sdk->events.end(),c));}
struct Host {
  size_t calls=0,live=0,fail_at=0;
  static void *take(void *v,size_t n){auto &h=*static_cast<Host*>(v);if(++h.calls==h.fail_at)return nullptr;void *p=std::malloc(n);if(p)++h.live;return p;}
  static void drop(void *v,void *p){auto &h=*static_cast<Host*>(v);assert(h.live);--h.live;std::free(p);}
  ~Host(){assert(!live);}
};
struct Owner {
  lie_gpu_resources *memory=nullptr;
  lie_gpu_transfers *transfers=nullptr;
  void *stream=nullptr,*blas=nullptr,*device=nullptr;
  explicit Owner(Host *host=nullptr,size_t budget=0){
    assert(lie_hip_gpu_resources_open_current(nullptr,&memory,nullptr)==LIE_OK);
    lie_gpu_resource_request q{LIE_GPU_STREAM,0,LIE_GPU_RESOURCE_NONBLOCKING,500,false};
    assert(lie_gpu_resources_take(memory,&q,&stream,nullptr)==LIE_OK);
    assert(sdk->stream_flags==hipStreamNonBlocking);
    assert(lie_gpu_resources_bind_stream(memory,stream,nullptr)==LIE_OK);
    q={LIE_GPU_BLAS,0,0,400,false};assert(lie_gpu_resources_take(memory,&q,&blas,nullptr)==LIE_OK);
    assert(lie_hip_gpu_resources_bind_blas(memory,blas,nullptr)==LIE_OK);
    assert(static_cast<FakeBlas*>(blas)->stream==stream);
    q={LIE_GPU_DEVICE,128,0,100,false};assert(lie_gpu_resources_take(memory,&q,&device,nullptr)==LIE_OK);
    if(host){
      lie_gpu_transfer_operations ops{nullptr,
        [](void*,void *dst,const void *src,size_t n,lie_gpu_transfer_direction dir,void *s,lie_error*){
          return hipMemcpyAsync(dst,src,n,dir==LIE_GPU_UPLOAD?hipMemcpyHostToDevice:hipMemcpyDeviceToHost,s)?LIE_BACKEND_FAILED:LIE_OK;},
        [](void*,void *s,lie_error*){return hipStreamSynchronize(s)?LIE_BACKEND_FAILED:LIE_OK;}};
      lie_gpu_transfer_options opt{LIE_GPU_TRANSFERS_ABI,sizeof(opt),budget,{host,Host::take,Host::drop}};
      assert(lie_gpu_transfers_open(stream,&ops,&opt,&transfers,nullptr)==LIE_OK);
    }else assert(lie_hip_gpu_transfers_open(stream,&transfers,nullptr)==LIE_OK);
    sdk->transfers=transfers;
  }
  ~Owner(){assert(!memory&&!transfers);}
  void close(){std::string error;assert(lie::vision_resources::Close(&transfers,&memory,&error));}
};
static void queued_lifetime(){
  for(unsigned round=0;round<64;++round){
    SDK state;sdk=&state;Host host;Owner owner(&host);
    size_t n=16+round;void *src=lie::vision_resources::Stage(owner.transfers,n);
    assert(reinterpret_cast<uintptr_t>(src)%alignof(max_align_t)==0);std::memset(src,round,n);
    assert(lie_gpu_transfers_copy(owner.transfers,owner.device,src,n,LIE_GPU_UPLOAD,nullptr)==LIE_OK);
    assert(lie_gpu_transfers_release(owner.transfers,src,nullptr)==LIE_BACKEND_FAILED);
    assert(lie_gpu_transfers_prepare_release(owner.transfers,owner.memory,nullptr)==LIE_OK);
    assert(events('S')==1&&!std::memcmp(owner.device,src,n));
    assert(lie_gpu_transfers_release(owner.transfers,src,nullptr)==LIE_OK);
    // A new copy after an earlier resource drain must obtain a new proof.
    void *dst=lie::vision_resources::Stage(owner.transfers,n);
    assert(lie_gpu_transfers_copy(owner.transfers,dst,owner.device,n,LIE_GPU_READBACK,nullptr)==LIE_OK);
    assert(lie_gpu_transfers_prepare_release(owner.transfers,owner.memory,nullptr)==LIE_OK);
    assert(events('S')==2);for(size_t i=0;i<n;++i)assert(static_cast<unsigned char*>(dst)[i]==round);
    owner.close();assert(events('S')==2);
    auto a=std::find(state.events.begin(),state.events.end(),'a');
    auto b=std::find(state.events.begin(),state.events.end(),'b');
    auto q=std::find(state.events.begin(),state.events.end(),'q');assert(a<b&&b<q);
  }
}
static void partial_transfer(){
  SDK state;sdk=&state;Host host;Owner owner(&host);
  void *src=lie::vision_resources::Stage(owner.transfers,64);std::memset(src,0x73,64);
  sdk->failure='C';assert(lie_gpu_transfers_copy(owner.transfers,owner.device,src,64,LIE_GPU_UPLOAD,nullptr)==LIE_BACKEND_FAILED);
  assert(host.live==2&&!sdk->queued.empty());
  sdk->failure='S';assert(lie_gpu_transfers_prepare_release(owner.transfers,owner.memory,nullptr)==LIE_BACKEND_FAILED);
  assert(lie_gpu_transfers_close(&owner.transfers,nullptr)==LIE_BACKEND_FAILED&&owner.transfers&&host.live==2);
  assert(lie_gpu_transfers_release(owner.transfers,src,nullptr)==LIE_BACKEND_FAILED);
  sdk->failure=0;owner.close();assert(host.live==0);
}
static void release_failures(){
  for(char failure: {'a','b','q'}){
    SDK state;sdk=&state;Owner owner;
    sdk->failure=failure;std::string error;
    assert(!lie::vision_resources::Close(&owner.transfers,&owner.memory,&error)&&owner.memory);
    assert(error.find(failure=='b'?"GPU BLAS resource release":"GPU resource release")!=std::string::npos);
    sdk->failure=0;owner.close();
  }
}
static void partial_control(){
  for(char op:{'Q','B','L'}){
    SDK state;sdk=&state;lie_gpu_resources *memory=nullptr;
    assert(lie_hip_gpu_resources_open_current(nullptr,&memory,nullptr)==LIE_OK);
    void *stream=nullptr,*blas=nullptr;
    lie_gpu_resource_request q{LIE_GPU_STREAM,0,LIE_GPU_RESOURCE_NONBLOCKING,500,false};
    sdk->partial=true;sdk->failure=op;void *sentinel=reinterpret_cast<void*>(uintptr_t(0x1234));
    if(op=='Q'){
      assert(lie_gpu_resources_take(memory,&q,&sentinel,nullptr)==LIE_BACKEND_FAILED);
      assert(sentinel==reinterpret_cast<void*>(uintptr_t(0x1234)));
    }else{
      assert(lie_gpu_resources_take(memory,&q,&stream,nullptr)==LIE_OK);
      assert(lie_gpu_resources_bind_stream(memory,stream,nullptr)==LIE_OK);
      q={LIE_GPU_BLAS,0,0,400,false};
      if(op=='B')assert(lie_gpu_resources_take(memory,&q,&sentinel,nullptr)==LIE_BACKEND_FAILED);
      else {assert(lie_gpu_resources_take(memory,&q,&blas,nullptr)==LIE_OK);assert(lie_hip_gpu_resources_bind_blas(memory,blas,nullptr)==LIE_BACKEND_FAILED);}
    }
    sdk->failure=0;sdk->partial=false;assert(lie_gpu_resources_close(&memory,nullptr)==LIE_OK);
  }
}
static void refusal_and_owner(){
  SDK state;sdk=&state;Host host;Owner owner(&host);void *p=lie::vision_resources::Stage(owner.transfers,16);
  std::memset(p,0x35,16);
  size_t before=state.events.size();unsigned char external[32]={0};void *saved=reinterpret_cast<void*>(uintptr_t(0x1234));
  host.fail_at=host.calls+1;assert(lie_gpu_transfers_stage(owner.transfers,8,&saved,nullptr)==LIE_RESOURCE_LIMIT);
  assert(saved==reinterpret_cast<void*>(uintptr_t(0x1234)));
  assert(lie_gpu_transfers_stage(owner.transfers,SIZE_MAX,&saved,nullptr)==LIE_RESOURCE_LIMIT);
  assert(lie_gpu_transfers_copy(owner.transfers,p,owner.device,17,LIE_GPU_READBACK,nullptr)==LIE_INVALID);
  assert(lie_gpu_transfers_copy(owner.transfers,external,owner.device,8,LIE_GPU_READBACK,nullptr)==LIE_INVALID);
  assert(lie_gpu_transfers_copy(owner.transfers,owner.device,p,17,LIE_GPU_UPLOAD,nullptr)==LIE_INVALID);
  assert(lie_hip_gpu_resources_bind_blas(owner.memory,owner.device,nullptr)==LIE_INVALID);
  lie_gpu_resources *existing=owner.memory;
  assert(lie_hip_gpu_resources_open_current(nullptr,&existing,nullptr)==LIE_INVALID&&existing==owner.memory);
  lie_gpu_resources *other_memory=nullptr;
  assert(lie_hip_gpu_resources_open(3,reinterpret_cast<void*>(uintptr_t(0x4321)),&other_memory,nullptr)==LIE_OK);
  assert(lie_gpu_transfers_prepare_release(owner.transfers,other_memory,nullptr)==LIE_INVALID);
  assert(lie_gpu_resources_close(&other_memory,nullptr)==LIE_OK);
  std::thread other([&]{
    lie_gpu_transfer_info info{};assert(lie_gpu_transfers_inspect(owner.transfers,&info,nullptr)==LIE_WRONG_OWNER);
    assert(lie_gpu_transfers_close(&owner.transfers,nullptr)==LIE_WRONG_OWNER);
    assert(lie_hip_gpu_resources_bind_blas(owner.memory,owner.blas,nullptr)==LIE_WRONG_OWNER);
  });other.join();assert(state.events.size()==before);
  sdk->reenter=true;assert(lie_gpu_transfers_copy(owner.transfers,owner.device,p,16,LIE_GPU_UPLOAD,nullptr)==LIE_OK);
  owner.close();
}
static void independent_embedding(){
  for(bool fail_free:{false,true}) {
    SDK state;sdk=&state;Owner owner;lie_gpu_resources *embedding=nullptr;
    lie::vision_resources::OpenChild(owner.memory,owner.stream,&embedding);
    void *data=lie::vision_resources::Allocate(embedding,64);
    owner.close();assert(events('S')==1); // Encoding queue is now destroyed.
    std::string error;
    if(fail_free){sdk->failure='a';assert(!lie::vision_resources::CloseEmbedding(&embedding,data,&error)&&embedding);sdk->failure=0;}
    assert(lie::vision_resources::CloseEmbedding(&embedding,data,&error)&&!embedding);
    assert(events('S')==1); // No use of the stale borrowed encoding queue.
  }
  SDK state;sdk=&state;Owner owner;lie_gpu_resources *embedding=nullptr;
  lie::vision_resources::OpenChild(owner.memory,owner.stream,&embedding);
  sdk->failure='A';sdk->partial=true;void *data=nullptr;
  lie_gpu_resource_request q{LIE_GPU_DEVICE,64,0,0,false};
  assert(lie_gpu_resources_take(embedding,&q,&data,nullptr)==LIE_BACKEND_FAILED&&!data);
  sdk->failure=0;sdk->partial=false;std::string error;
  assert(lie::vision_resources::CloseEmbedding(&embedding,data,&error)&&!embedding);
  owner.close();
}
static void staging_budget(){
  SDK state;sdk=&state;Host host;Owner owner(&host,24);
  void *a=lie::vision_resources::Stage(owner.transfers,16),*b=nullptr;
  assert(lie_gpu_transfers_stage(owner.transfers,9,&b,nullptr)==LIE_RESOURCE_LIMIT&&!b);
  b=lie::vision_resources::Stage(owner.transfers,8);
  assert(lie_gpu_transfers_release(owner.transfers,a,nullptr)==LIE_OK);
  a=lie::vision_resources::Stage(owner.transfers,16);
  lie_gpu_transfer_info info{};
  assert(lie_gpu_transfers_inspect(owner.transfers,&info,nullptr)==LIE_OK);
  assert(info.staging_bytes==24&&info.staging_buffers==2&&!info.pending);
  assert(lie_gpu_transfers_release(owner.transfers,b,nullptr)==LIE_OK);
  assert(lie_gpu_transfers_release(owner.transfers,a,nullptr)==LIE_OK);
  owner.close();
}
static void scoped_parent(){
  SDK state;sdk=&state;Owner owner;
  void *p=lie::vision_resources::Stage(owner.transfers,16);std::memset(p,0x6b,16);
  assert(lie_gpu_transfers_copy(owner.transfers,owner.device,p,16,LIE_GPU_UPLOAD,nullptr)==LIE_OK);
  assert(lie_gpu_resources_begin_scope(owner.memory,nullptr)==LIE_OK);
  assert(lie_gpu_resources_begin_scope(owner.memory,nullptr)==LIE_OK);
  const auto before=state.events.size();std::string error;
  assert(!lie::vision_resources::Close(&owner.transfers,&owner.memory,&error));
  assert(owner.transfers&&owner.memory);
  lie_gpu_transfer_info transfer{};lie_gpu_resource_info resource{};
  assert(lie_gpu_transfers_inspect(owner.transfers,&transfer,nullptr)==LIE_OK&&!transfer.failed&&transfer.pending);
  assert(lie_gpu_resources_inspect(owner.memory,&resource,nullptr)==LIE_OK&&!resource.closing&&!resource.failed);
  assert(lie_gpu_resources_release(owner.memory,owner.device,false,nullptr)==LIE_INVALID);
  std::thread other([&]{assert(lie_gpu_resources_end_scope(owner.memory,nullptr)==LIE_WRONG_OWNER);});other.join();
  assert(lie_gpu_resources_end_scope(owner.memory,nullptr)==LIE_OK);
  assert(lie_gpu_resources_prepare_close(owner.memory,nullptr)==LIE_INVALID);
  assert(state.events.size()==before); // No drain/free while a scope borrows it.
  assert(lie_gpu_resources_end_scope(owner.memory,nullptr)==LIE_OK);
  assert(lie_gpu_resources_end_scope(owner.memory,nullptr)==LIE_INVALID);
  owner.close();assert(events('S')==1);
}
int main(){queued_lifetime();partial_transfer();release_failures();partial_control();refusal_and_owner();
  independent_embedding();staging_budget();scoped_parent();
  std::puts("GPU transfer/BLAS ownership: PASS (CPU fake SDK, no inference)");}
