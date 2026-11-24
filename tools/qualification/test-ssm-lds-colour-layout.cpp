// SPDX-License-Identifier: MIT
// Exact integer transport/ownership proof,not a CPU model forward.
#include "ssm-lds-colour-layout.h"
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>

static unsigned slot(unsigned mode,unsigned k,unsigned row,unsigned word) {
  if(mode==1)return lie_ssm_lds_colour(k,row,word);
  return word^((row>>1)&3u)^(mode==2?(k&1u):0u);
}
static std::uint32_t tag(unsigned panel,unsigned k,unsigned row,unsigned word,unsigned d) {
  return ((panel+1u)<<24)|(k<<20)|(row<<8)|(word<<4)|d;
}
static unsigned address(unsigned panel,unsigned k,unsigned row,unsigned word,unsigned d,unsigned mode) {
  const unsigned rows=panel?128:256,base=panel?8192:0;
  const unsigned at=base+(k*rows+row)*16+slot(mode,k,row,word)*4+d;
  assert(at<12288);return at;
}
int main() {
  std::uint64_t stores=0,reads=0;unsigned rejected=0;
  for(unsigned live:{0u,1u,31u,32u,127u,128u}) {
    std::array<std::uint32_t,12288> data{};std::array<unsigned,12288> seen{};
    for(unsigned panel=0;panel<2;++panel)
      for(unsigned tid=0;tid<256;++tid)
        for(unsigned p=0;p<(panel?1u:2u);++p) {
          const unsigned unit=p*256+tid,k=unit%2,row=unit/2;
          for(unsigned word=0;word<4;++word)for(unsigned d=0;d<4;++d) {
            const unsigned at=address(panel,k,row,word,d,1);
            assert(seen[at]++==0);
            data[at]=panel&&row>=live?0:tag(panel,k,row,word,d);++stores;
          }
        }
    for(auto n:seen)assert(n==1);
    auto mismatch=[&](unsigned mode,bool bad_k){
      std::uint64_t bad=0;
      for(unsigned wave=0;wave<8;++wave)for(unsigned lane=0;lane<32;++lane)
        for(unsigned k=0;k<2;++k)for(unsigned panel=0;panel<2;++panel)
          for(unsigned tile=0;tile<(panel?8u:2u);++tile) {
            // Consumer logical coordinates come from the native WMMA map,
            // independently of the cooperative producer's unit/2 ownership.
            const unsigned row=panel?tile*16+(lane&15):wave*32+tile*16+(lane&15);
            for(unsigned word=0;word<4;++word)for(unsigned d=0;d<4;++d) {
              const auto expected=panel&&row>=live?0:tag(panel,k,row,word,d);
              bad+=data[address(panel,bad_k?0:k,row,word,d,mode)]!=expected;
              if(mode==1&&!bad_k)++reads;
            }
          }
      return bad;
    };
    assert(mismatch(1,false)==0);
    assert(mismatch(0,false)>0);++rejected; // Unchanged consumer misses the new layout.
    assert(mismatch(2,false)>0);++rejected; // Wrong colour bit changes values.
    assert(mismatch(1,true)>0);++rejected; // Wrong K slab is not a valid permutation.
    // Inverse per-row slot mapping is complete and all 16B vectors stay aligned.
    for(unsigned k=0;k<2;++k)for(unsigned row=0;row<256;++row) {
      unsigned mask=0;
      for(unsigned w=0;w<4;++w){const auto q=lie_ssm_lds_colour(k,row,w);assert(q<4);mask|=1u<<q;assert(lie_ssm_lds_colour(k,row,q)==w);}
      assert(mask==15);
    }
  }
  assert(stores==73728&&reads==491520&&rejected==18);
  std::printf("{\"GPU_used\":false,\"LDS_bytes\":49152,\"raw_word_stores\":%llu,\"independent_consumer_checks\":%llu,\"wrong_layout_or_K_refusals\":%u}\n",static_cast<unsigned long long>(stores),static_cast<unsigned long long>(reads),rejected);
}
