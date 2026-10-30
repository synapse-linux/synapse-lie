// SPDX-License-Identifier: MIT
// Independent coverage/original64bit address oracle; not numerical inference.
#include "ssm-q8-native-offset.h"
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>

static bool output_coverage(unsigned bm,unsigned wm,unsigned wn,
                            unsigned active_tokens,bool omit_lane) {
  const unsigned wr=bm/(16*wm),wt=128/(16*wn);
  if (wm*wn!=8 || wr!=2 || wt%2 || active_tokens>128) return false;
  std::vector<unsigned> cells(bm*active_tokens);
  // Independent oracle: each valid token owns every output row exactly once.
  for (unsigned wave=0;wave<8;++wave)
    for (unsigned lane=0;lane<32;++lane) {
      if (omit_lane && wave==7 && lane==31) continue;
      for (unsigned j=0;j<wt;j+=2)
        for (unsigned group=0;group<2;++group)
          for (unsigned l=0;l<8;++l)
            for (unsigned row_half=0;row_half<2;++row_half) {
              const unsigned token=((wave%wn)*wt+j+group)*16+(lane%16);
              const unsigned row=(wave/wn)*wr*16+row_half*16+2*l+lane/16;
              if (row>=bm || token>=128) return false;
              if (token<active_tokens) ++cells[token*bm+row];
            }
    }
  return std::all_of(cells.begin(),cells.end(),[](unsigned n){return n==1;});
}

int main() {
  std::uint64_t offsets=0,words=0;
  std::vector<unsigned char> blocks(16384*80);
  // Candidate BM128 has one weight block per thread, parent BM256 has two.
  // Test every original quant block, including the last row/stage, separately.
  for (unsigned bm:{128u,256u}) {
    std::fill(blocks.begin(),blocks.end(),0);
    for (unsigned rb=0;rb<16384;rb+=bm)
      for (unsigned tid=0;tid<256;++tid)
        for (unsigned part=0;part<bm/128;++part)
          for (unsigned kb=0;kb<80;kb+=2) {
            const std::uint64_t original_row=rb+(part*256+tid)/2;
            const std::uint64_t original_block=original_row*80+kb+tid%2;
            const auto got=lie_ssm_q8_native_stage_offset(
                lie_ssm_q8_native_row_offset(rb,tid,part),kb,tid);
            assert(got==original_block*34 && got<=LIE_SSM_Q8_BYTES-34);
            assert(original_block<blocks.size() && blocks[original_block]++==0);
            // Every even base phase retains the original unaligned code loads.
            for (unsigned phase=0;phase<16;phase+=2)
              for (unsigned code_offset:{2u,18u}) {
                const auto a=std::uint64_t(phase)+got+code_offset;
                const auto oracle=std::uint64_t(phase)+original_block*34+code_offset;
                assert(a==oracle && a+16<=phase+LIE_SSM_Q8_BYTES);
                ++words;
              }
            ++offsets;
          }
    assert(std::all_of(blocks.begin(),blocks.end(),[](unsigned char n){return n==1;}));
  }
  unsigned maps=0,negative=0;
  for (unsigned tail:{1u,3u,15u,16u,17u,31u,32u,33u,63u,64u,65u,95u,96u,97u,127u,128u}) {
    assert(output_coverage(256,8,1,tail,false));
    assert(output_coverage(128,4,2,tail,false));maps+=2;
  }
  for (const auto bm:{128u,256u}) {
    assert(!output_coverage(bm,bm==128?4:8,bm==128?2:1,128,true));++negative;
  }
  // Compute panels would be32KiB; unchanged convolution scratch sets36KiB.
  constexpr unsigned panels=(128*2+128*2)*32*2;
  constexpr unsigned transpose=8*32*36*4;
  static_assert(panels==32768 && transpose==36864);
  std::printf("{\"GPU_used\":false,\"original_offset_checks\":%llu,"
      "\"aligned_phase_word_checks\":%llu,\"full_or_tail_output_maps\":%u,"
      "\"missing_lane_refused\":%u,\"candidate_compute_panels_bytes\":%u,"
      "\"required_convolution_scratch_bytes\":%u}\n",
      static_cast<unsigned long long>(offsets),static_cast<unsigned long long>(words),
      maps,negative,panels,transpose);
}
