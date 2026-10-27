/* SPDX-License-Identifier: MIT */
/* Integer address/bit transport only, not model or numerical inference. */
#include "../tools/qualification/ssm-b-striped-map.h"
#include <assert.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>
int main(void) {
  uint32_t seen[128*2*4]={0};uint64_t words=0,zeros=0,halves=0;
  for(uint32_t piece=0;piece<4;++piece)for(uint32_t tid=0;tid<256;++tid){
    const lie_ssm_b_word_task t=lie_ssm_b_striped_task(tid,piece);
    assert(t.token<128&&t.k32<2&&t.word<4);
    assert(!seen[(t.token*2+t.k32)*4+t.word]++);
  }
  for(unsigned i=0;i<1024;++i)assert(seen[i]==1);
  const uint32_t rows[]={1024,1025,1055,1056,2047,2048,2049,8192};
  for(unsigned c=0;c<sizeof(rows)/sizeof(*rows);++c)
    for(uint32_t base=0;base<rows[c];base+=128)
      for(uint32_t stage=0;stage<80;stage+=2){
        memset(seen,0,sizeof(seen));
        for(uint32_t piece=0;piece<4;++piece)for(uint32_t tid=0;tid<256;++tid){
          const lie_ssm_b_word_task t=lie_ssm_b_striped_task(tid,piece);
          uint64_t off=UINT64_MAX;
          const bool live=lie_ssm_b_striped_offset(base,tid,piece,stage,rows[c],&off);
          assert(live==((uint64_t)base+t.token<rows[c]));
          if(!live){assert(off==UINT64_MAX);++zeros;continue;}
          assert(off%8==0&&off+8<=(uint64_t)rows[c]*2560);
          /* Independent dense element coordinates, not an alternate fetch
           * implementation. Every half word must retain its original bits. */
          for(unsigned h=0;h<8;++h){
            const uint64_t absolute=off+h;
            assert(absolute/2560==(uint64_t)base+t.token);
            assert(absolute%2560==(stage+t.k32)*32u+t.word*8u+h);
            ++halves;
          }
          assert(!seen[(t.token*2+t.k32)*4+t.word]++);++words;
        }
        for(uint32_t t=0;t<128;++t)for(unsigned k=0;k<2;++k)for(unsigned w=0;w<4;++w)
          assert(seen[(t*2+k)*4+w]==(base+t<rows[c]?1u:0u));
      }
  printf("{\"GPU_used\":false,\"unique_panel_words\":1024,\"transported_words\":%"PRIu64",\"exact_half_coordinates\":%"PRIu64",\"zero_tail_words\":%"PRIu64"}\n",words,halves,zeros);
}
