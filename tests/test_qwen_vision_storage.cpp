// SPDX-License-Identifier: MIT
// CPU integer-layout and fake asynchronous transfer/lifetime fixtures only.
#include "lie/hip_qwen_vision_input.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <limits>
#include <map>
#include <memory>
#include <pthread.h>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
static void require(bool ok,const char *why){if(!ok)throw std::runtime_error(why);}
struct OriginalGrid{uint32_t offset=0,height=0,width=0;bool operator==(const OriginalGrid&)const=default;};
static_assert(sizeof(OriginalGrid)==sizeof(lie_qwen_image_grid));
static_assert(alignof(OriginalGrid)==alignof(lie_qwen_image_grid));
static_assert(offsetof(OriginalGrid,width)==offsetof(lie_qwen_image_grid,width));
namespace original {
struct RopeLayout{
 std::vector<OriginalGrid> images;
 std::array<int32_t,3> Position(uint32_t)const;int32_t Delta()const;
 uint32_t PrefixLength()const;RopeLayout Prefix(uint32_t)const;void Validate(uint32_t)const;
 bool operator==(const RopeLayout&)const=default;
};
#include "reference/vision_layout_original.inc"
}
namespace selected {
struct RopeLayout{
 std::vector<lie_qwen_image_grid> images;
 std::array<int32_t,3> Position(uint32_t)const;int32_t Delta()const;
 uint32_t PrefixLength()const;RopeLayout Prefix(uint32_t)const;void Validate(uint32_t)const;
 bool operator==(const RopeLayout&)const=default;
};
#include "reference/vision_layout_selected.inc"
}
struct Copy{void *dst;const void *src;size_t bytes;};
struct Backend{
 std::map<void*,size_t> device,host;
 std::vector<std::pair<char,size_t>> events;
 std::vector<Copy> queue;
 size_t allocations=0,fail_allocate=0,host_calls=0,fail_host=0,drains=0,fail_drain=0;
 char failure=0;bool partial=false,reenter=false,check_sources=true;
 lie_qwen_vision_input *root=nullptr;
 ~Backend(){if(!device.empty()||!host.empty()||!queue.empty())std::abort();}
 bool owns_host(const void *p,size_t bytes)const{
  for(auto &[base,n]:host) {
   if(uintptr_t(p)>=uintptr_t(base)&&uintptr_t(p)-uintptr_t(base)<=n&&bytes<=n-(uintptr_t(p)-uintptr_t(base)))return true;
  }
  return false;
 }
};
static void *host_allocate(void *v,size_t n){auto &b=*static_cast<Backend*>(v);if(++b.host_calls==b.fail_host)return nullptr;void *p=std::malloc(n);if(p)b.host[p]=n;return p;}
static void host_release(void *v,void *p){auto &b=*static_cast<Backend*>(v);if(!p)return;auto at=b.host.find(p);require(at!=b.host.end(),"foreign host release");for(auto &c:b.queue)require(!(uintptr_t(c.src)>=uintptr_t(p)&&uintptr_t(c.src)-uintptr_t(p)<at->second),"host source freed before transfer retirement");b.host.erase(at);std::free(p);}
static lie_status device_allocate(void *v,const lie_gpu_resource_request *q,void **out,lie_error*){
 auto &b=*static_cast<Backend*>(v);require(q->kind==LIE_GPU_DEVICE&&!q->zero&&!q->flags,"vision allocation flags changed");b.events.emplace_back('A',q->bytes);
 bool failure=++b.allocations==b.fail_allocate;
 if(!failure||b.partial){void *p=std::malloc(q->bytes);require(p,"fake device allocation");b.device[p]=q->bytes;*out=p;}
 return failure?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_status zero(void*,lie_gpu_resource_kind,void*,size_t,void*,bool,lie_error*){throw std::runtime_error("new vision zero operation");}
static lie_status device_release(void *v,lie_gpu_resource_kind kind,void *p,lie_error*){
 auto &b=*static_cast<Backend*>(v);auto at=b.device.find(p);require(at!=b.device.end()&&kind==LIE_GPU_DEVICE,"foreign/double device free");b.events.emplace_back('F',at->second);
 if(b.failure=='F')return LIE_BACKEND_FAILED;
 for(auto &c:b.queue)require(c.dst!=p,"device destination freed before transfer retirement");
 b.device.erase(at);std::free(p);return LIE_OK;
}
static lie_status copy(void *v,void *dst,const void *src,size_t bytes,lie_error*){
 auto &b=*static_cast<Backend*>(v);require(b.device.contains(dst)&&bytes<=b.device[dst],"copy outside device storage");
 if(b.check_sources)require(b.owns_host(src,bytes),"copy source not owned by C17");
 b.events.emplace_back('H',bytes);b.queue.push_back({dst,src,bytes});return b.failure=='H'?LIE_BACKEND_FAILED:LIE_OK;
}
static lie_status drain(void *v,lie_error*){
 auto &b=*static_cast<Backend*>(v);b.events.emplace_back('D',0);
 if(b.reenter){lie_qwen_vision_input_info i{};require(lie_qwen_vision_input_inspect(b.root,&i,nullptr)==LIE_BACKEND_FAILED,"callback reentry accepted");}
 if(++b.drains==b.fail_drain||b.failure=='D')return LIE_BACKEND_FAILED;
 for(auto &c:b.queue){if(b.check_sources)require(b.owns_host(c.src,c.bytes),"queued source was lost");std::memcpy(c.dst,c.src,c.bytes);}b.queue.clear();return LIE_OK;
}
static lie_status memory_drain(void *v,void*,lie_error *e){return drain(v,e);}
static lie_status open(Backend &b,void *stream,lie_qwen_vision_input **out,lie_error *e){
 lie_gpu_resource_operations mops{&b,device_allocate,zero,device_release,memory_drain};
 lie_gpu_resource_options mopt{LIE_GPU_RESOURCES_ABI,sizeof(lie_gpu_resource_options),0,0,0,{&b,host_allocate,host_release}};
 lie_gpu_resources *m=nullptr;auto rc=lie_gpu_resources_open(0,stream,&mops,&mopt,&m,e);if(rc)return rc;
 lie_qwen_vision_input_operations ops{&b,copy,drain};lie_qwen_vision_input_options opt{LIE_QWEN_VISION_INPUT_ABI,sizeof(lie_qwen_vision_input_options),{&b,host_allocate,host_release}};
 rc=lie_qwen_vision_input_open(&m,stream,&ops,&opt,out,e);if(m)require(lie_gpu_resources_close(&m,nullptr)==LIE_OK,"untransferred memory owner cleanup");if(!rc)b.root=*out;return rc;
}
extern "C" lie_status lie_hip_qwen_vision_input_open(uint32_t device,void *stream,lie_qwen_vision_input **out,lie_error *e){require(device==0&&stream,"fake vision factory binding");return open(*static_cast<Backend*>(stream),stream,out,e);}
using hipStream_t=Backend*;using hipError_t=int;constexpr int hipSuccess=0,hipMemcpyHostToDevice=1;
using DeviceRope=lie_qwen_device_rope;
namespace original {
inline Backend *active=nullptr;
template<class T>static int hipMalloc(T **out,size_t bytes){lie_gpu_resource_request q{LIE_GPU_DEVICE,bytes,0,0,false};void *p=nullptr;int rc=device_allocate(active,&q,&p,nullptr);if(!rc)*out=static_cast<T*>(p);return rc;}
static int hipFree(void *p){return device_release(active,LIE_GPU_DEVICE,p,nullptr);}
static int hipMemcpyAsync(void *dst,const void *src,size_t n,int kind,Backend *b){require(kind==hipMemcpyHostToDevice,"copy direction changed");return copy(b,dst,src,n,nullptr);}
static int hipStreamSynchronize(Backend *b){return drain(b,nullptr);}
static const char *hipGetErrorString(int){return "Fake HIP failure";}
static void Check(hipError_t rc){if(rc)throw std::runtime_error(hipGetErrorString(rc));}
struct Encoder{};struct Prompt{RopeLayout rope;std::vector<int> images;std::vector<uint8_t> cache_identity;};
struct DeviceInput{
 const float *lie_frequencies_=nullptr;float lie_attention_=1;uint32_t lie_rotary_dim_=0;
 RopeLayout layout_;std::shared_ptr<const Prompt> prompt_;std::shared_ptr<Encoder> encoder_;
 std::vector<std::shared_ptr<int>> embeddings_;DeviceRope *descriptor_=nullptr;int32_t *positions_=nullptr;size_t capacity_=0;
 ~DeviceInput();void Configure(std::shared_ptr<const Prompt>,std::shared_ptr<Encoder>,hipStream_t);
 void SetRopeScaling(const float*,uint32_t,float,hipStream_t);void RestoreLayout(const RopeLayout&,hipStream_t);
};
#include "reference/vision_storage_original.inc"
}
namespace selected {
struct Encoder{};struct Prompt{RopeLayout rope;std::vector<int> images;std::vector<uint8_t> cache_identity;};
struct DeviceInput{
 lie_qwen_vision_input *storage_=nullptr;RopeLayout layout_;
 std::shared_ptr<const Prompt> prompt_;std::shared_ptr<Encoder> encoder_;std::vector<std::shared_ptr<int>> embeddings_;
 ~DeviceInput();void LieStorage(hipStream_t);bool LieCloseStorage(std::string*);
 const DeviceRope *rope()const{return lie_qwen_vision_input_rope(storage_);}
 void Configure(std::shared_ptr<const Prompt>,std::shared_ptr<Encoder>,hipStream_t);
 void SetRopeScaling(const float*,uint32_t,float,hipStream_t);void RestoreLayout(const RopeLayout&,hipStream_t);
};
#include "reference/vision_storage_selected.inc"
}
static size_t layout_oracle(){
 size_t cases=0;
 for(unsigned round=0;round<128;++round){
  original::RopeLayout before;selected::RopeLayout after;uint32_t end=0;
  for(unsigned i=0;i<round%9;++i){uint32_t height=1+(round+i)%7,width=1+(round*3+i)%9,offset=end+(round+i)%11;before.images.push_back({offset,height,width});after.images.push_back({offset,height,width});end=offset+height*width;}
  before.Validate(INT32_MAX);after.Validate(INT32_MAX);
  require(before.PrefixLength()==after.PrefixLength()&&before.Delta()==after.Delta(),"prefix/delta changed");
  for(uint32_t token=0;token<end+24;++token){require(before.Position(token)==after.Position(token),"integer image position changed");auto a=before.Prefix(token);auto b=after.Prefix(token);require(a.images.size()==b.images.size(),"retained grid count changed");for(size_t i=0;i<a.images.size();++i)require(a.images[i].offset==b.images[i].offset&&a.images[i].height==b.images[i].height&&a.images[i].width==b.images[i].width,"prefix truncated grid");++cases;}
 }
 for(unsigned mode=0;mode<5;++mode){
  original::RopeLayout a;selected::RopeLayout b;
  if(mode==0){a.images={{1,0,2}};b.images={{1,0,2}};}
  if(mode==1){a.images={{1,2,0}};b.images={{1,2,0}};}
  if(mode==2){a.images={{1,2,2},{2,2,2}};b.images={{1,2,2},{2,2,2}};}
  if(mode==3){a.images={{UINT32_MAX,2,2}};b.images={{UINT32_MAX,2,2}};}
  if(mode==4){a.images.resize(257);b.images.resize(257);}
  std::string x,y;try{a.Validate(8192);}catch(const std::invalid_argument &e){x=e.what();}try{b.Validate(8192);}catch(const std::invalid_argument &e){y=e.what();}require(!x.empty()&&x==y,"layout refusal changed");++cases;
 }
 int32_t out[3]={7,8,9};lie_qwen_image_grid invalid{UINT32_MAX,UINT32_MAX,UINT32_MAX};
 require(lie_qwen_vision_layout_position(&invalid,1,UINT32_MAX,out,nullptr)==LIE_INVALID&&out[0]==7&&out[1]==8&&out[2]==9,"invalid output mutation");return cases;
}
static size_t snapshot_grid_oracle(){
 size_t cases=0;
 for(unsigned round=0;round<128;++round){
  original::RopeLayout old;uint32_t end=0;
  for(unsigned i=0;i<round%9;++i){const uint32_t h=1+(round+i)%7,w=1+(round*3+i)%9,offset=end+(round+i)%11;old.images.push_back({offset,h,w});end=offset+h*w;}
  const size_t bytes=old.images.size()*sizeof(OriginalGrid);
  std::vector<uint8_t> unaligned(bytes+1);
  if(bytes)std::memcpy(unaligned.data()+1,old.images.data(),bytes);
  old.Validate(8192);
  std::array<lie_qwen_image_grid,LIE_QWEN_VISION_MAX_GRIDS> decoded{};
  require(lie_qwen_vision_layout_decode_native(unaligned.data()+1,bytes,
          old.images.size(),8192,decoded.data(),decoded.size(),nullptr)==LIE_OK,
          "native snapshot grids rejected");
  for(size_t i=0;i<old.images.size();++i)
   require(decoded[i].offset==old.images[i].offset&&decoded[i].height==old.images[i].height&&decoded[i].width==old.images[i].width,"native snapshot grid changed");
  if(bytes){
   const auto previous=decoded;
   require(lie_qwen_vision_layout_decode_native(unaligned.data()+1,bytes-1,
           old.images.size(),8192,decoded.data(),decoded.size(),nullptr)==LIE_INVALID&&
           decoded==previous,"truncated snapshot changed output");
  }
  ++cases;
 }
 const lie_qwen_image_grid bad{1,0,2},sentinel{77,88,99};
 lie_qwen_image_grid output=sentinel;
 require(lie_qwen_vision_layout_decode_native(reinterpret_cast<const uint8_t*>(&bad),
         sizeof(bad),1,8192,&output,1,nullptr)==LIE_INVALID&&output==sentinel,
         "invalid snapshot changed output");
 require(lie_qwen_vision_layout_decode_native(nullptr,0,0,8192,nullptr,0,nullptr)==LIE_OK,
         "empty snapshot grid rejected");
 require(lie_qwen_vision_layout_decode_native(nullptr,0,257,8192,&output,1,nullptr)==LIE_INVALID&&
         output==sentinel,"oversized snapshot grid accepted");
 return cases;
}
static size_t compact_snapshot_oracle(){
 size_t cases=0;
 for(unsigned round=0;round<128;++round){
  original::RopeLayout old;uint32_t end=0;
  for(unsigned i=0;i<round%9;++i){const uint32_t h=1+(round+i)%7,w=1+(round*3+i)%9,offset=end+(round+i)%11;old.images.push_back({offset,h,w});end=offset+h*w;}
  const uint32_t frontier=round%2?end+1:end/2;
  const auto prefix=old.Prefix(frontier);
  std::vector<lie_qwen_image_grid> source;
  for(const auto& grid:old.images)
   source.push_back({grid.offset,grid.height,grid.width});
  lie_qwen_vision_snapshot_grids retained{};
  require(lie_qwen_vision_snapshot_capture(source.data(),source.size(),
          frontier,&retained,nullptr)==LIE_OK&&
          retained.count==prefix.images.size(),"compact snapshot prefix changed");
  std::vector<uint8_t> reference(retained.count*12),encoded(reference.size());
  for(size_t i=0;i<prefix.images.size();++i){
   const uint32_t values[]={prefix.images[i].offset,prefix.images[i].height,prefix.images[i].width};
   for(size_t field=0;field<3;++field)for(size_t byte=0;byte<4;++byte)
    reference[i*12+field*4+byte]=static_cast<uint8_t>(values[field]>>(8*byte));
  }
  require(lie_qwen_vision_snapshot_encode_le(&retained,8192,encoded.data(),
          encoded.size(),nullptr)==LIE_OK&&encoded==reference,
          "compact snapshot bytes changed");
  lie_qwen_vision_snapshot_grids decoded{};
  require(lie_qwen_vision_snapshot_decode_le(encoded.data(),encoded.size(),
          retained.count,8192,&decoded,nullptr)==LIE_OK&&
          decoded.count==retained.count,"compact snapshot decode failed");
  for(size_t i=0;i<decoded.count;++i)
   require(decoded.grids[i].offset==prefix.images[i].offset&&
           decoded.grids[i].height==prefix.images[i].height&&
           decoded.grids[i].width==prefix.images[i].width,
           "compact snapshot decoded grid changed");
  if(!encoded.empty()){
   const auto before=decoded;
   require(lie_qwen_vision_snapshot_decode_le(encoded.data(),encoded.size()-1,
           retained.count,8192,&decoded,nullptr)==LIE_INVALID&&
           !std::memcmp(&decoded,&before,sizeof(decoded)),
           "truncated compact snapshot changed output");
  }
  ++cases;
 }
 lie_qwen_vision_snapshot_grids invalid{};invalid.count=1;
 invalid.grids[0]={1,0,2};
 uint8_t destination[12];std::memset(destination,0x5a,sizeof(destination));
 require(lie_qwen_vision_snapshot_encode_le(&invalid,8192,destination,
         sizeof(destination),nullptr)==LIE_INVALID&&
         std::all_of(std::begin(destination),std::end(destination),
                     [](uint8_t byte){return byte==0x5a;}),
         "invalid compact layout changed output");
 return cases;
}
static void same_descriptor(const DeviceRope *a,const DeviceRope *b,Backend &old,Backend &now){
 require(a&&b,"missing descriptor");DeviceRope x,y;std::memcpy(&x,a,sizeof(x));std::memcpy(&y,b,sizeof(y));
 require(x.prefix_length==y.prefix_length&&x.delta==y.delta&&x.lie_frequencies==y.lie_frequencies&&x.lie_attention==y.lie_attention&&x.lie_rotary_dim==y.lie_rotary_dim,"descriptor fields changed");
 require(bool(x.positions)==bool(y.positions),"position storage changed");
 if(x.positions){require(old.device.at(const_cast<int32_t*>(x.positions))==now.device.at(const_cast<int32_t*>(y.positions)),"position capacity changed");require(!std::memcmp(x.positions,y.positions,size_t(x.prefix_length)*3*sizeof(int32_t)),"position payload changed");}
}
static size_t storage_oracle(){
 size_t cases=0;static const float frequencies[4]={1,2,3,4};
 for(unsigned round=0;round<32;++round){
  Backend a,b;a.check_sources=false;original::active=&a;
  {
   original::DeviceInput before;selected::DeviceInput after;
   original::RopeLayout x;selected::RopeLayout y;before.RestoreLayout(x,&a);after.RestoreLayout(y,&b);require(a.events.empty()&&b.events.empty(),"empty layout allocated GPU storage");
   before.SetRopeScaling(frequencies,8,1.25F,&a);after.SetRopeScaling(frequencies,8,1.25F,&b);same_descriptor(before.descriptor_,after.rope(),a,b);
   for(unsigned step=0;step<5;++step){x.images={{round%7,1+step,2+step}};y.images={{round%7,1+step,2+step}};before.RestoreLayout(x,&a);after.RestoreLayout(y,&b);same_descriptor(before.descriptor_,after.rope(),a,b);require(a.events==b.events,"successful transfer/growth order changed");++cases;}
   auto old_prompt=std::make_shared<original::Prompt>();auto new_prompt=std::make_shared<selected::Prompt>();
   old_prompt->rope=x;new_prompt->rope=y;old_prompt->images={1};new_prompt->images={1};old_prompt->cache_identity={1,2};new_prompt->cache_identity={1,2};
   auto old_encoder=std::make_shared<original::Encoder>();auto new_encoder=std::make_shared<selected::Encoder>();
   before.Configure(old_prompt,old_encoder,&a);after.Configure(new_prompt,new_encoder,&b);
   before.embeddings_[0]=std::make_shared<int>(7);after.embeddings_[0]=std::make_shared<int>(7);
   before.Configure(old_prompt,old_encoder,&a);after.Configure(new_prompt,new_encoder,&b);
   require(before.embeddings_[0]&&after.embeddings_[0]&&a.events==b.events,"same request identity lost embedding reuse");
   before.Configure(old_prompt,std::make_shared<original::Encoder>(),&a);after.Configure(new_prompt,std::make_shared<selected::Encoder>(),&b);
   require(!before.embeddings_[0]&&!after.embeddings_[0]&&a.events==b.events,"changed encoder retained stale embeddings");
   x.images.clear();y.images.clear();before.RestoreLayout(x,&a);after.RestoreLayout(y,&b);same_descriptor(before.descriptor_,after.rope(),a,b);require(a.events==b.events,"empty restore order changed");
  }
  // Retirement adds one explicit queue drain before the original free order.
  auto events=b.events;require(events.size()==a.events.size()+1,"unexpected close sequence");events.erase(events.end()-3);require(events==a.events,"descriptor/positions free order changed");
 }
 original::active=nullptr;return cases;
}
static lie_qwen_vision_input_info info(lie_qwen_vision_input *r){lie_qwen_vision_input_info i{};require(lie_qwen_vision_input_inspect(r,&i,nullptr)==LIE_OK,"inspect failed");return i;}
static void check_layout(lie_qwen_vision_input *r,const lie_qwen_image_grid *expected,size_t count){
 const lie_qwen_image_grid *actual=nullptr;size_t size=0;
 require(lie_qwen_vision_input_layout(r,&actual,&size,nullptr)==LIE_OK&&size==count,"retained layout count changed");
 for(size_t i=0;i<count;++i)require(actual[i]==expected[i],"retained layout changed");
}
static void close(lie_qwen_vision_input *&r){require(lie_qwen_vision_input_close(&r,nullptr)==LIE_OK&&!r,"close failed");}
static void *foreign(void *p){lie_qwen_vision_input_info i{};return reinterpret_cast<void*>(uintptr_t(lie_qwen_vision_input_inspect(static_cast<lie_qwen_vision_input*>(p),&i,nullptr)));}
static void faults(){
 const lie_qwen_image_grid grid{3,2,3};
 {
  Backend b;b.fail_drain=2;lie_qwen_vision_input *r=nullptr;require(open(b,&b,&r,nullptr)==LIE_OK,"completion failure setup");
  require(lie_qwen_vision_input_restore(r,&grid,1,nullptr)==LIE_BACKEND_FAILED&&info(r).pending&&info(r).staging_bytes>0&&!info(r).prefix_length&&b.queue.size()==2,"failed completion lost pending sources/committed frontier");
  check_layout(r,nullptr,0);
  b.fail_drain=0;close(r);
 }
 {
 Backend b;lie_qwen_vision_input *r=nullptr;static const float frequencies[4]={1,2,3,4};require(open(b,&b,&r,nullptr)==LIE_OK,"scale failure setup");b.failure='H';
  require(lie_qwen_vision_input_scale(r,frequencies,8,1.25F,nullptr)==LIE_BACKEND_FAILED&&info(r).pending&&b.queue.size()==1,"failed descriptor copy lost its persistent host source");
  b.failure='D';require(lie_qwen_vision_input_retire(r,nullptr)==LIE_BACKEND_FAILED&&r&&!b.host.empty(),"failed descriptor retirement freed host metadata");
  b.failure=0;close(r);
 }
 {
  Backend b;lie_qwen_vision_input *r=nullptr;
  const lie_qwen_image_grid pair[]={{3,2,3},{20,1,2}};
  require(open(b,&b,&r,nullptr)==LIE_OK,"retained layout setup");
  require(lie_qwen_vision_input_restore(r,pair,2,nullptr)==LIE_OK,"retained layout restore");
  check_layout(r,pair,2);
  require(lie_qwen_vision_input_restore(r,nullptr,0,nullptr)==LIE_OK,"empty layout restore");
  check_layout(r,nullptr,0);close(r);
 }
 for(char fault:{'H','D','F'}){
  Backend b;lie_qwen_vision_input *r=nullptr;require(open(b,&b,&r,nullptr)==LIE_OK,"fault setup");
  if(fault=='F'){require(lie_qwen_vision_input_restore(r,&grid,1,nullptr)==LIE_OK,"growth setup");check_layout(r,&grid,1);b.failure='F';lie_qwen_image_grid larger{3,3,4};require(lie_qwen_vision_input_restore(r,&larger,1,nullptr)==LIE_BACKEND_FAILED&&info(r).capacity==9,"failed free lost original capacity");check_layout(r,&grid,1);}
  else {b.failure=fault;require(lie_qwen_vision_input_restore(r,&grid,1,nullptr)==LIE_BACKEND_FAILED,"injected transfer failure not returned");check_layout(r,nullptr,0);}
  require(info(r).failed&&info(r).staging_bytes>0,"failed transfer lost staging");size_t n=b.events.size();require(lie_qwen_vision_input_restore(r,&grid,1,nullptr)==LIE_BACKEND_FAILED&&b.events.size()==n,"failed owner accepts restore");
  b.failure='D';require(lie_qwen_vision_input_retire(r,nullptr)==LIE_BACKEND_FAILED&&r&&info(r).closing,"failed retirement discarded owner");
  require(!lie_qwen_vision_input_rope(r),"closing owner exposes descriptor");
  b.failure='F';require(lie_qwen_vision_input_retire(r,nullptr)==LIE_BACKEND_FAILED&&r&&info(r).device_bytes>0,"failed device close discarded owner");
  b.failure=0;require(lie_qwen_vision_input_retire(r,nullptr)==LIE_OK&&info(r).retired&&!info(r).device_bytes&&!info(r).staging_bytes,"retirement retry failed");
  n=b.events.size();require(lie_qwen_vision_input_retire(r,nullptr)==LIE_OK&&b.events.size()==n,"retired metadata repeats backend close");close(r);
 }
 for(size_t failed_at:{size_t(1),size_t(2)})for(bool partial:{false,true}){
  Backend b;b.fail_allocate=failed_at;b.partial=partial;lie_qwen_vision_input *r=nullptr;require(open(b,&b,&r,nullptr)==LIE_OK,"allocation fault setup");
  require(lie_qwen_vision_input_restore(r,&grid,1,nullptr)==LIE_BACKEND_FAILED&&info(r).failed,"allocation fault lost state");b.fail_allocate=0;close(r);
 }
 Backend b;lie_qwen_vision_input *r=nullptr;require(open(b,&b,&r,nullptr)==LIE_OK,"owner setup");pthread_t t;void *rc=nullptr;require(!pthread_create(&t,nullptr,foreign,r)&&!pthread_join(t,&rc)&&uintptr_t(rc)==LIE_WRONG_OWNER,"foreign owner accepted");
 require(lie_qwen_vision_input_bind(r,nullptr,nullptr)==LIE_INVALID,"wrong bound queue accepted");b.reenter=true;require(lie_qwen_vision_input_restore(r,&grid,1,nullptr)==LIE_OK,"reentry fixture failed");b.reenter=false;close(r);
 for(size_t failed_at=1;failed_at<=7;++failed_at){Backend a;a.fail_host=failed_at;lie_qwen_vision_input *p=nullptr;auto status=open(a,&a,&p,nullptr);if(status==LIE_OK){status=lie_qwen_vision_input_restore(p,&grid,1,nullptr);require(status==LIE_OK||status==LIE_RESOURCE_LIMIT,"host failure status");if(status==LIE_RESOURCE_LIMIT)check_layout(p,nullptr,0);a.fail_host=0;if(status==LIE_RESOURCE_LIMIT&&!info(p).failed)require(lie_qwen_vision_input_restore(p,&grid,1,nullptr)==LIE_OK,"host-only staging refusal blocks retry");close(p);}else require(status==LIE_RESOURCE_LIMIT&&!p,"open metadata failure transfer");}
}
int main(){try{auto layouts=layout_oracle(),snapshots=snapshot_grid_oracle(),compact=compact_snapshot_oracle(),transfers=storage_oracle();faults();std::cout<<"Original layout comparisons: "<<layouts<<"; native snapshot grids: "<<snapshots<<"; compact snapshot grids: "<<compact<<"; original transfer walks: "<<transfers<<"; retained-source/fault fixtures passed. CPU only.\n";return 0;}catch(const std::exception &e){std::cerr<<e.what()<<'\n';return 1;}}
