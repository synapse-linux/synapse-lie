/* SPDX-License-Identifier: MIT */
/* Integer ownership/lifetime model only; no numerical model forward. */
#include "ssm-b-pingpong-map.h"
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

static uint64_t stores, reads, zeros;

static uint32_t tag(unsigned token,unsigned k32,unsigned word) {
  return UINT32_C(0x40000000) | (token<<12) | (k32<<4) | word;
}

static unsigned address(unsigned slot,unsigned token,unsigned word) {
  return (slot*128+token)*16+((word/4)^((token>>1)&3))*4+word%4;
}

static void publish(uint32_t *arena,unsigned k_begin,unsigned t_begin,
                    unsigned batch,unsigned mutant) {
  for(unsigned tid=0;tid<256;++tid) {
    const unsigned token=tid/2,k32=tid%2;
    unsigned slot=lie_ssm_b_pingpong_slot(k_begin,k32);
    if(mutant==1)slot=k32; /* Next panel overwrites the current panel. */
    for(unsigned chunk=0;chunk<4;++chunk) {
      for(unsigned lane=0;lane<4;++lane) {
        unsigned word=chunk*4+lane;
        const bool live=t_begin+token<batch;
        if(!live && mutant==2)continue; /* Poison must be replaced by zeros. */
        unsigned target=address(slot,token,word);
        if(mutant==3)target=address(slot,token/2,word); /* Lost token owner. */
        arena[target]=live?tag(t_begin+token,k_begin+k32+(mutant==4?2:0),word):0;
        if(!mutant){++stores;if(!live)++zeros;}
      }
    }
  }
}

static bool run(unsigned batch,unsigned t_begin,unsigned mutant) {
  uint32_t arena[4*128*16];
  for(unsigned i=0;i<4*128*16;++i)arena[i]=UINT32_C(0xdeadbeef);
  publish(arena,0,t_begin,batch,mutant);
  for(unsigned k_begin=0;k_begin<80;k_begin+=2) {
    /* The native entry barrier publishes current B. The future panel is
     * produced before WMMA, while all current consumers still retain access. */
    if(k_begin+2<80)publish(arena,k_begin+2,t_begin,batch,mutant);
    for(unsigned token=0;token<128;++token) {
      for(unsigned k32=0;k32<2;++k32) {
        unsigned slot=lie_ssm_b_pingpong_slot(k_begin,k32);
        if(mutant==1)slot=k32;
        assert(slot<4);
        for(unsigned word=0;word<16;++word) {
          const uint32_t expected=t_begin+token<batch
            ?tag(t_begin+token,k_begin+k32,word):0;
          if(arena[address(slot,token,word)]!=expected)return false;
          if(!mutant)++reads;
        }
      }
    }
    /* The unchanged terminal barrier retires current readers before reuse. */
  }
  return true;
}

int main(void) {
  const unsigned batches[]={1,2,15,16,17,31,32,33,63,64,65,127,128,129,
                            2047,2048,2049,8192};
  unsigned tiles=0;
  for(unsigned n=0;n<sizeof(batches)/sizeof(batches[0]);++n) {
    for(unsigned t=0;t<batches[n];t+=128) {
      assert(run(batches[n],t,0));++tiles;
    }
  }
  for(unsigned bad=1;bad<=4;++bad)assert(!run(129,128,bad));
  assert(stores==reads && zeros>0);
  printf("{\"passed\":true,\"CPU_integer_ownership_only\":true,"
         "\"tiles\":%u,\"stores\":%llu,\"consumer_reads\":%llu,"
         "\"zero_tail_words\":%llu,\"rejected_mutants\":4}\n",tiles,
         (unsigned long long)stores,(unsigned long long)reads,
         (unsigned long long)zeros);
  return 0;
}
