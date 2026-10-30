// SPDX-License-Identifier: MIT
// Independent64bit coordinates; integer ownership only,no CPU model forward.
#include "ssm-q8-token-buffer-probe.h"
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <vector>
int main() {
  uint64_t weights=0,inputs=0,tails=0,refused=0,outputs=0,wrong_owners=0;
  std::vector<unsigned char>seen(16384*80,0);
  for(uint32_t row=0;row<16384;row+=256)
  for(uint32_t thread=0;thread<512;++thread)
  for(uint32_t kb=0;kb<80;kb+=2) {
    uint32_t offset=0;assert(lie_ssm_q8_token_buffer_offset(row,thread,kb,&offset));
    const uint64_t independent=((uint64_t(row)+thread/2)*80+kb+thread%2)*34;
    assert(offset==independent && offset+34<=LIE_SSM_Q8_BYTES);
    assert(++seen[offset/34]==1);++weights;
    uint32_t native=0;
    assert(lie_ssm_q8_source_offset(row,thread%256,thread/256,kb,&native));
    assert(native==offset);
  }
  for(auto n:seen)assert(n==1);
  for(uint32_t rows:{1024u,1025u,1055u,1056u,2047u,2048u,2049u,8192u}) {
    std::vector<unsigned char>input_seen(size_t(rows)*320,0);
    for(uint32_t tile=0;tile<(rows+255)/256;++tile)
    for(uint32_t thread=0;thread<512;++thread)
    for(uint32_t kb=0;kb<80;kb+=2)for(uint32_t v=0;v<4;++v) {
      const uint64_t token=uint64_t(tile)*256+thread/2;
      const uint64_t word=token*320+(kb+thread%2)*4+v;
      if(token<rows){assert(++input_seen[word]==1);++inputs;}else ++tails;
    }
    for(auto n:input_seen)assert(n==1);
  }
  // WMMA accumulator ownership:each of16 waves owns2x8 fragments,8F32/lane.
  // Two complete cohorts reuse8LDS transpose slices after a CTA barrier.
  std::vector<unsigned char>output_seen(256*256,0);
  for(uint32_t wave=0;wave<16;++wave)
  for(uint32_t lane=0;lane<32;++lane)
  for(uint32_t i=0;i<2;++i)for(uint32_t j=0;j<8;++j)
  for(uint32_t v=0;v<8;++v) {
    // Canonical wave_row=wave_id/WN and wave_tok=wave_id%WN,WN=2.
    const uint32_t row=((wave/2)*2+i)*16+v*2+lane/16;
    const uint32_t token=((wave%2)*8+j)*16+lane%16;
    assert(row<256 && token<256 && ++output_seen[token*256+row]==1);++outputs;
    // Independent inverse ownership:two token cohorts per32-feature group.
    assert((row/32)*2+token/128==wave);
    // The prior permuted mapping still covers the whole tile. Coverage alone
    // cannot qualify which wave owns a cell;retain it as a negative control.
    const uint32_t wrong_row=((wave%8)*2+i)*16+v*2+lane/16;
    const uint32_t wrong_token=((wave/8)*8+j)*16+lane%16;
    wrong_owners+=((wrong_row/32)*2+wrong_token/128!=wave);
  }
  for(auto n:output_seen)assert(n==1);
  assert(wrong_owners==57344);
  for(unsigned defect=0;defect<6;++defect) {
    uint32_t out=123,row=0,thread=0,kb=0;
    if(defect==0)row=1;
    if(defect==1)row=16384;
    if(defect==2)thread=512;
    if(defect==3)kb=1;
    if(defect==4)kb=80;
    assert(!lie_ssm_q8_token_buffer_offset(row,thread,kb,defect==5?nullptr:&out));
    assert(out==123);++refused;
  }
  std::printf("{\"GPU_used\":false,\"original_Q8_blocks\":%llu,\"live_F16_vectors\":%llu,\"masked_tail_vectors\":%llu,\"output_coordinates\":%llu,\"wrong_wave_owners_detected\":%llu,\"invalid_coordinates\":%llu}\n",
    (unsigned long long)weights,(unsigned long long)inputs,(unsigned long long)tails,
    (unsigned long long)outputs,(unsigned long long)wrong_owners,(unsigned long long)refused);
}
