// SPDX-License-Identifier: MIT
// CPU fixtures only: extracted MIT Gufo/LIE R886 loader methods, fake device
// callbacks and actual C17 route policies. No device operation or model forward.
#include "lie/qwen_matrix.h"
#include "lie/qwen_blas.h"
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <map>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace core {
enum class GgmlType : std::uint32_t { kF32=0, kF16=1, kQ8_0=8, kBF16=30 };
}
constexpr unsigned LIE_GPU_DEVICE=1;
constexpr std::size_t kTailMargin=4096;
static std::size_t live_allocations=0,checks=0;
static void check(bool ok) {++checks;if(!ok)throw std::runtime_error("CPU stack fixture invariant failed");}
struct TensorRef {
  core::GgmlType type{};
  std::size_t cols{},rows{};
  std::uint32_t shard{};
  std::uint64_t file_offset{};
  std::string_view name{"fixture"};
  std::vector<unsigned char> payload;
  bool empty()const{return payload.empty();}
  std::size_t SizeBytes()const{return payload.size();}
};
struct DeviceTensor {
  void* data{};
  core::GgmlType type{},lie_source_type{};
  std::uint32_t cols{},rows{};
};
struct Conversion {void* source;void* destination;std::size_t count;bool widen{false};};
struct lie_gpu_resources {
  std::map<void*,std::size_t> owned;
  unsigned takes{},zeros{},fail_take{},fail_zero{};
  ~lie_gpu_resources(){for(const auto& [p,n]:owned){(void)n;std::free(p);--live_allocations;}}
  bool contains(void* p,std::size_t n)const{
    const auto a=reinterpret_cast<std::uintptr_t>(p);
    for(const auto& [start,bytes]:owned){
      const auto b=reinterpret_cast<std::uintptr_t>(start);
      if(a>=b && a-b<=bytes && n<=bytes-(a-b))return true;
    }
    return false;
  }
};
struct lie_weight_upload {
  lie_gpu_resources* resources;
  std::map<std::pair<std::uint32_t,std::uint64_t>,std::vector<unsigned char>> source;
  std::vector<std::pair<std::uint32_t,std::uint64_t>> order;
  unsigned copies{},fail_copy{};
};
namespace lie::hip_resources {
bool Take(lie_gpu_resources* r,unsigned kind,std::size_t n,unsigned priority,void** p,std::string* error){
  check(kind==LIE_GPU_DEVICE && priority==100 && n<=1024*1024);
  if(++r->takes==r->fail_take){if(error)*error="Fixture allocation refusal";return false;}
  *p=std::malloc(n);if(!*p)throw std::bad_alloc();
  std::memset(*p,0xa5,n);r->owned[*p]=n;++live_allocations;return true;
}
bool ZeroAsync(lie_gpu_resources* r,void* p,std::size_t n,void* stream,std::string* error){
  check(stream==nullptr && r->contains(p,n));
  if(++r->zeros==r->fail_zero){if(error)*error="Fixture tail refusal";return false;}
  std::memset(p,0,n);return true;
}
}
namespace lie::weight_upload {
bool Copy(lie_weight_upload* s,std::uint32_t shard,std::uint64_t offset,std::size_t n,void* p,std::string* error){
  if(++s->copies==s->fail_copy){if(error)*error="Fixture staging refusal";return false;}
  const auto key=std::make_pair(shard,offset);const auto at=s->source.find(key);
  check(at!=s->source.end() && at->second.size()==n && s->resources->contains(p,n));
  s->order.push_back(key);std::memcpy(p,at->second.data(),n);return true;
}
}

namespace parent_loader {
struct Uploader {
  lie_weight_upload* stager;
  std::vector<Conversion>& conversions;
  lie_gpu_resources* resources;
  std::size_t& bytes;
  std::size_t& max_half_cols;
  std::size_t& max_q8_cols;
  std::string* error;
  bool ok{true};
  std::uint32_t shard_base{0};

  void Fail(const std::string& message) {
    if (ok && error != nullptr) {
      *error = message;
    }
    ok = false;
  }

  DeviceTensor Stack(std::initializer_list<const TensorRef*> parts) {
    DeviceTensor d;
    if (!ok) {
      return d;
    }
    std::size_t rows = 0;
    std::size_t size = 0;
    const core::GgmlType type = (*parts.begin())->type;
    d.lie_source_type = type;
    for (const TensorRef* t : parts) {
      if (t->empty() || t->type != type || t->cols != (*parts.begin())->cols ||
          (type != core::GgmlType::kF32 && type != core::GgmlType::kQ8_0)) {
        Fail("stacked upload needs F32 or Q8_0 tensors of one shape");
        return d;
      }
      rows += t->rows;
      size += t->SizeBytes();
    }
    void* ptr = nullptr;
    if (!lie::hip_resources::Take(resources,LIE_GPU_DEVICE,size + kTailMargin,100,&ptr,error)) {
      Fail("hipMalloc failed for stacked tensor");
      return d;
    }
    bytes += size + kTailMargin;
    std::size_t offset = 0;
    for (const TensorRef* t : parts) {
      if (!lie::weight_upload::Copy(stager,shard_base + t->shard, t->file_offset, t->SizeBytes(),
                       static_cast<std::uint8_t*>(ptr) + offset, error)) {
        Fail("upload failed for " + std::string(t->name));
        return d;
      }
      offset += t->SizeBytes();
    }
    if (type == core::GgmlType::kQ8_0) {
      if(!lie::hip_resources::ZeroAsync(resources,static_cast<std::uint8_t*>(ptr) + size,kTailMargin,nullptr,error)) {
      ok=false;return d;
    }
      d.data = ptr;
      d.type = type;
      d.cols = static_cast<std::uint32_t>((*parts.begin())->cols);
      d.rows = static_cast<std::uint32_t>(rows);
      max_q8_cols = std::max<std::size_t>(max_q8_cols, d.cols);
      return d;
    }
    const std::size_t count = size / sizeof(float);
    void* half = nullptr;
    if (!lie::hip_resources::Take(resources,LIE_GPU_DEVICE,count * sizeof(std::uint16_t) + kTailMargin,100,&half,error)) {
      Fail("hipMalloc failed for stacked tensor");
      return d;
    }
    bytes += count * sizeof(std::uint16_t) + kTailMargin;
    // Keep the small F32 stacks until the disk pipeline drains. Converting
    // each router immediately would serialize every layer's uploads.
    conversions.push_back({ptr, half, count});
    if(!lie::hip_resources::ZeroAsync(resources,static_cast<std::uint8_t*>(half) + count * 2,kTailMargin,nullptr,error)) {
      ok=false;return d;
    }
    d.data = half;
    d.type = core::GgmlType::kF16;
    d.cols = static_cast<std::uint32_t>((*parts.begin())->cols);
    d.rows = static_cast<std::uint32_t>(rows);
    max_half_cols = std::max<std::size_t>(max_half_cols, d.cols);
    return d;
  }

};
}

namespace original_loader {
struct Uploader {
  lie_weight_upload* stager;
  std::vector<Conversion>& conversions;
  lie_gpu_resources* resources;
  std::size_t& bytes;
  std::size_t& max_half_cols;
  std::size_t& max_q8_cols;
  std::string* error;
  bool ok{true};
  std::uint32_t shard_base{0};

  void Fail(const std::string& message) {
    if (ok && error != nullptr) {
      *error = message;
    }
    ok = false;
  }

  DeviceTensor Stack(std::initializer_list<const TensorRef*> parts) {
    DeviceTensor d;
    if (!ok) {
      return d;
    }
    std::size_t rows = 0;
    std::size_t size = 0;
    const core::GgmlType type = (*parts.begin())->type;
    d.lie_source_type = type;
    for (const TensorRef* t : parts) {
      if (t->empty() || t->type != type || t->cols != (*parts.begin())->cols ||
          (type != core::GgmlType::kF32 && type != core::GgmlType::kQ8_0)) {
        Fail("stacked upload needs F32 or Q8_0 tensors of one shape");
        return d;
      }
      rows += t->rows;
      size += t->SizeBytes();
    }
    void* ptr = nullptr;
    if (!lie::hip_resources::Take(resources,LIE_GPU_DEVICE,size + kTailMargin,100,&ptr,error)) {
      Fail("hipMalloc failed for stacked tensor");
      return d;
    }
    bytes += size + kTailMargin;
    std::size_t offset = 0;
    for (const TensorRef* t : parts) {
      if (!lie::weight_upload::Copy(stager,shard_base + t->shard, t->file_offset, t->SizeBytes(),
                       static_cast<std::uint8_t*>(ptr) + offset, error)) {
        Fail("upload failed for " + std::string(t->name));
        return d;
      }
      offset += t->SizeBytes();
    }
      if(!lie::hip_resources::ZeroAsync(resources,static_cast<std::uint8_t*>(ptr) + size,kTailMargin,nullptr,error)) {
      ok=false;return d;
    }
      d.data = ptr;
      d.type = type;
      d.cols = static_cast<std::uint32_t>((*parts.begin())->cols);
      d.rows = static_cast<std::uint32_t>(rows);
      if (type == core::GgmlType::kQ8_0)
        max_q8_cols = std::max<std::size_t>(max_q8_cols, d.cols);
      return d;
  }

};
}


struct Fixture {
  lie_gpu_resources resources;
  lie_weight_upload stager{&resources,{}, {},0,0};
  std::vector<Conversion> conversions;
  std::size_t bytes{},max_half{},max_q8{};
  std::string error;
  template<class U>U uploader(){return U{&stager,conversions,&resources,bytes,max_half,max_q8,&error};}
  void add(const TensorRef& t,unsigned base){stager.source[{base+t.shard,t.file_offset}]=t.payload;}
};
static TensorRef tensor(core::GgmlType type,std::size_t k,std::size_t rows,unsigned shard){
  TensorRef t;t.type=type;t.cols=k;t.rows=rows;t.shard=shard;t.file_offset=shard*64;
  const auto bytes=type==core::GgmlType::kQ8_0?rows*(k/32)*34:rows*k*4;
  t.payload.resize(bytes);
  if(type==core::GgmlType::kQ8_0){
    for(std::size_t i=0;i<bytes;++i)t.payload[i]=static_cast<unsigned char>(i*13+shard*17);
  }else{
    constexpr std::uint32_t words[]={0,0x80000000,0x3f800001,0xbf800003,0x2b000000,
      0xab800000,0x00000001,0x007fffff,0x7f7fffff,0x7f800000,0xff800000,0x7fc12345};
    for(std::size_t i=0;i<bytes/4;++i){const auto w=words[(i+shard)%std::size(words)];
      std::memcpy(t.payload.data()+i*4,&w,4);}
  }
  return t;
}
static std::vector<unsigned char> joined(const TensorRef& a,const TensorRef& b){
  auto all=a.payload;all.insert(all.end(),b.payload.begin(),b.payload.end());return all;
}
static bool raw_matches(const Fixture& f,const DeviceTensor& d,const std::vector<unsigned char>& expected){
  if(!d.data || !f.resources.owned.contains(d.data) ||
     f.resources.owned.at(d.data)!=expected.size()+kTailMargin)return false;
  const auto* p=static_cast<const unsigned char*>(d.data);
  return std::memcmp(p,expected.data(),expected.size())==0 &&
      std::all_of(p+expected.size(),p+expected.size()+kTailMargin,[](unsigned char v){return v==0;});
}
template<class U>static void successful_stack(bool original_f32,core::GgmlType type){
  Fixture f;auto u=f.uploader<U>();u.shard_base=10;
  const auto k=type==core::GgmlType::kQ8_0?32u:7u;
  auto a=tensor(type,k,2,1),b=tensor(type,k,3,2);f.add(a,10);f.add(b,10);
  const auto d=u.Stack({&a,&b});const auto expected=joined(a,b);
  check(u.ok && f.error.empty() && d.lie_source_type==type && d.cols==k && d.rows==5);
  check(f.stager.order==std::vector<std::pair<std::uint32_t,std::uint64_t>>{{11,a.file_offset},{12,b.file_offset}});
  if(type==core::GgmlType::kQ8_0 || original_f32){
    check(d.type==type && raw_matches(f,d,expected) && f.conversions.empty());
    check(f.resources.takes==1 && f.bytes==expected.size()+kTailMargin && f.max_half==0);
    check(f.max_q8==(type==core::GgmlType::kQ8_0?k:0));
    // Deliberately corrupt the copied payload and guard. Both must fail the
    // complete raw-byte comparison; no truncated/prefix-only oracle.
    auto* p=static_cast<unsigned char*>(d.data);p[expected.size()-1]^=1;
    check(!raw_matches(f,d,expected));p[expected.size()-1]^=1;
    p[expected.size()+kTailMargin-1]=1;check(!raw_matches(f,d,expected));
    p[expected.size()+kTailMargin-1]=0;check(raw_matches(f,d,expected));
  }else{
    check(d.type==core::GgmlType::kF16 && f.resources.takes==2 && f.conversions.size()==1);
    check(f.conversions[0].destination==d.data && !f.conversions[0].widen);
    check(f.conversions[0].count==expected.size()/4 && f.max_half==k && f.max_q8==0);
    check(std::memcmp(f.conversions[0].source,expected.data(),expected.size())==0);
    // No emulated conversion or numerical claim for the parent's pending GPU
    // conversion. This fixture observes preparation descriptors/ownership only.
  }
  for(auto rows:{1u,2u,4u,8u,9u,32u,96u,2048u})for(bool prefill:{false,true}){
    if(type==core::GgmlType::kQ8_0)continue;
    const lie_qwen_dense_request request{static_cast<std::uint32_t>(d.type),d.cols,d.rows,rows,prefill,f.max_half};
    lie_qwen_dense_route route{};check(lie_qwen_dense_route_make(&request,&route,nullptr)==LIE_OK);
    const bool matrix=prefill||rows>8;
    check(route==(matrix?(original_f32?LIE_QWEN_DENSE_F32_BLAS:LIE_QWEN_DENSE_F16_BLASLT):LIE_QWEN_DENSE_SMALL));
    if(matrix){lie_matrix_plan plan{};check(lie_qwen_blas_plan_make(request.storage_type,d.rows,rows,d.cols,&plan,nullptr)==LIE_OK);
      check(plan.variant==(original_f32?LIE_QWEN_BLAS_F32:LIE_QWEN_BLAS_LT));check(plan.cached==!original_f32);}
  }
}
template<class U>static void refusals(core::GgmlType type){
  for(unsigned fail=0;fail<4;++fail){
    Fixture f;auto u=f.uploader<U>();auto a=tensor(type,type==core::GgmlType::kQ8_0?32:7,2,1),b=a;
    b.shard=2;b.file_offset=128;f.add(a,0);f.add(b,0);
    if(fail==0)f.resources.fail_take=1;
    if(fail==1)f.stager.fail_copy=1;
    if(fail==2)f.stager.fail_copy=2;
    if(fail==3)f.resources.fail_zero=1;
    const auto d=u.Stack({&a,&b});check(!u.ok && !d.data && !f.error.empty() && f.conversions.empty());
    check(f.resources.owned.size()==(fail==0?0u:1u));
  }
  for(unsigned bad=0;bad<3;++bad){
    Fixture f;auto u=f.uploader<U>();auto a=tensor(type,type==core::GgmlType::kQ8_0?32:7,2,1),b=a;
    if(bad==0)b.type=core::GgmlType::kF16;
    if(bad==1)++b.cols;
    if(bad==2)b.payload.clear();
    const auto d=u.Stack({&a,&b});check(!u.ok && !d.data && f.resources.takes==0 && f.conversions.empty());
  }
  Fixture f;auto u=f.uploader<U>();u.ok=false;f.error="Prior failure";
  auto a=tensor(type,type==core::GgmlType::kQ8_0?32:7,2,1);
  check(!u.Stack({&a}).data && f.resources.takes==0 && f.error=="Prior failure");
}
int main(){
  try{
    for(auto type:{core::GgmlType::kF32,core::GgmlType::kQ8_0}){
      successful_stack<parent_loader::Uploader>(false,type);check(live_allocations==0);
      successful_stack<original_loader::Uploader>(true,type);check(live_allocations==0);
      refusals<original_loader::Uploader>(type);check(live_allocations==0);
    }
    // A BF16 descriptor is a distinct arithmetic route, not an original-F32
    // control, even if some source weight words can be stored exactly in BF16.
    lie_qwen_dense_request bf16{LIE_GGUF_BF16,7,5,2048,true,7};lie_qwen_dense_route route{};
    check(lie_qwen_dense_route_make(&bf16,&route,nullptr)==LIE_OK && route==LIE_QWEN_DENSE_BF16_BLASLT);
    std::printf("{\"CPU_fixture_only\":true,\"checks\":%zu,\"live_allocations\":%zu,\"GPU_used\":false,\"model_forward\":false}\n",checks,live_allocations);
    return 0;
  }catch(const std::exception& e){std::fprintf(stderr,"%s\n",e.what());return 1;}
}
