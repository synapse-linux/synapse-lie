// SPDX-License-Identifier: MIT
// Integer address/ownership proof for every cached coefficient and consumer.
// No CPU model forward or floating-point arithmetic is performed.
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <utility>

static std::uint32_t original_bits(unsigned pattern,unsigned row,unsigned tap) {
  constexpr std::array<std::uint32_t,8>bits={0,0x80000000,1,
      0x007fffff,0x00800000,0x7f7fffff,0x7f800000,0x7fc01234};
  return row<10240?bits[pattern]^(std::uint32_t(row*4+tap)*0x00000101u):0;
}

static bool cache_matches(const std::array<std::uint32_t,8*32*4>&cache,
                          unsigned pattern,unsigned row_block) {
  for(unsigned row=0;row<256;++row)for(unsigned tap=0;tap<4;++tap)
    if(cache[row*4+tap]!=original_bits(pattern,row_block+row,tap))return false;
  return true;
}

int main() {
  constexpr unsigned offset=8*32*36*4,bytes=8*32*16;
  static_assert(offset==36864 && bytes==4096 && offset+bytes<=49152);
  std::uint64_t producers=0,consumers=0,zero_rows=0;
  unsigned defects_refused=0;
  std::array<std::uint32_t,8*32*4>cache{};
  for (unsigned pattern=0;pattern<8;++pattern)
    for (unsigned rb=0;rb<16384;rb+=256) {
      std::array<unsigned,256>seen{};
      for (unsigned tid=0;tid<256;++tid) {
        const unsigned wave=tid/32,lane=tid%32,row=rb+wave*32+lane;
        const unsigned slot=wave*32+lane;
        assert(slot<256 && seen[slot]++==0);
        for (unsigned tap=0;tap<4;++tap) {
          // Coordinate-varying raw32bit values cover signs,zeros,subnormals,
          // normal/extreme exponents,NaN payloads and infinities as transport.
          cache[slot*4+tap]=original_bits(pattern,row,tap);
          ++producers;
          if(row>=10240)++zero_rows;
        }
      }
      assert(cache_matches(cache,pattern,rb));
      cache[17*4+2]^=1;
      assert(!cache_matches(cache,pattern,rb));++defects_refused;
      cache[17*4+2]^=1;
      if(rb<10240) {
        std::swap(cache[0],cache[1]);
        assert(!cache_matches(cache,pattern,rb));++defects_refused;
        std::swap(cache[0],cache[1]);
      }
      // Independent native coordinate formula: row comes from output r0,
      // lane parity and vector component,never from producer cache indexing.
      for (unsigned wave=0;wave<8;++wave)
        for (unsigned lane=0;lane<32;++lane)
          for(unsigned j=0;j<8;j+=2)
            for(unsigned group=0;group<2;++group)
              for(unsigned v=0;v<4;++v)
                for(unsigned component=0;component<4;++component)
                  for(unsigned tap=0;tap<4;++tap) {
                    const unsigned native_row=rb+wave*32+(lane&1)*16+v*4+component;
                    const unsigned slot=wave*32+(lane&1)*16+v*4+component;
                    const auto oracle=original_bits(pattern,native_row,tap);
                    assert(cache[slot*4+tap]==oracle);
                    assert(offset+slot*16+tap*4+4<=offset+bytes);
                    ++consumers;
                  }
    }
  assert(producers==524288 && consumers==67108864 && zero_rows==196608);
  assert(defects_refused==832);
  // Wave slices cannot overlap the original output transpose or one another.
  for(unsigned wave=0;wave<8;++wave) {
    const unsigned low=offset+wave*32*16,high=low+32*16;
    assert(low>=36864 && high<=40960);
    if(wave)assert(low==offset+(wave-1)*32*16+32*16);
  }
  std::printf("{\"GPU_used\":false,\"coefficient_producers\":%llu,"
      "\"native_coordinate_consumers\":%llu,\"safe_zero_coefficients\":%llu,"
      "\"cache_bytes\":%u,\"transpose_bytes\":%u,\"existing_LDS_bytes\":49152,"
      "\"corrupted_or_swapped_taps_refused\":%u}\n",
      static_cast<unsigned long long>(producers),static_cast<unsigned long long>(consumers),
      static_cast<unsigned long long>(zero_rows),bytes,offset,defects_refused);
}
