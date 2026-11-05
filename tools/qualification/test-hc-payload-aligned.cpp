// SPDX-License-Identifier: MIT
// Execute the exact allocation-view adapter with a raw-allocation recorder.
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <utility>
#include <vector>
static void require(bool ok,const char *message){if(!ok)throw std::runtime_error(message);}
struct Owned {
  std::uintptr_t base=0x100000000;
  std::vector<std::pair<std::uintptr_t,std::size_t>> allocations;
  template<class T>T *take(std::size_t n){
    allocations.emplace_back(base,n*sizeof(T));return reinterpret_cast<T *>(base);
  }
};
#include "hc-payload-aligned.hpp"
int main(){
  unsigned accepted=0,refused=0;
  for(unsigned phase=0;phase<256;++phase){
    for(std::size_t n:{std::size_t(320)*10240+32,std::size_t(2049)*10240+32,
                       std::size_t(2049)*320+32}){
      HcPayloadAlignedOwned<16> h;h.base+=phase;
      auto *half=h.take<std::uint16_t>(n);
      const auto start=reinterpret_cast<std::uintptr_t>(half),payload=start+32;
      assert(h.allocations.size()==1&&h.allocations[0].first==h.base);
      assert(h.allocations[0].second==n*2+255&&payload%256==0);
      assert(start>=h.base&&start+n*2<=h.base+h.allocations[0].second);++accepted;
      HcPayloadAlignedOwned<16> f;f.base+=phase;
      auto *value=f.take<float>(n);
      const auto fs=reinterpret_cast<std::uintptr_t>(value);
      assert((fs+64)%256==0&&f.allocations.size()==1&&f.allocations[0].first==f.base);
      assert(fs>=f.base&&fs+n*4<=f.base+f.allocations[0].second);++accepted;
    }
  }
  for(std::size_t n:{std::size_t(0),SIZE_MAX,SIZE_MAX/2,SIZE_MAX/4}){
    HcPayloadAlignedOwned<16> f;
    try{(void)f.take<float>(n);assert(false);}catch(const std::runtime_error&){++refused;}
    assert(f.allocations.empty());
  }
  HcPayloadAlignedOwned<16> near;near.base=UINTPTR_MAX-100;
  try{(void)near.take<float>(1024);assert(false);}catch(const std::runtime_error&){++refused;}
  assert(near.allocations.size()==1&&near.allocations[0].first==near.base);
  HcPayloadAlignedOwned<SIZE_MAX> guard;
  try{(void)guard.take<float>(1024);assert(false);}catch(const std::runtime_error&){++refused;}
  assert(guard.allocations.empty());
  assert(accepted==1536&&refused==6);
  std::printf("{\"passed\":true,\"GPU_used\":false,\"aligned_views\":%u,\"refusals\":%u,\"original_allocation_identity_retained\":true}\n",accepted,refused);
}
