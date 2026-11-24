/* SPDX-License-Identifier: MIT */
/* Independent CPU address/bit-transport oracle; not a GPU numerical forward. */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int main(void) {
  uint64_t reads=0,writes=0;
  for(unsigned seed=0;seed<65536;++seed) {
    uint16_t original[80],shared[10][8];unsigned char seen[10][8]={{0}};
    for(unsigned block=0;block<80;++block)
      original[block]=(uint16_t)(seed+block*251u);
    memset(shared,0,sizeof(shared));
    for(unsigned worker=0;worker<64;++worker)for(unsigned j=0;j<5;++j) {
      const unsigned lane=worker%32,wave=worker/32;
      const unsigned step=wave+2*j,group=lane/4,kqs=2*(lane%4);
      if(kqs==0) {
        assert(!seen[step][group]++);
        shared[step][group]=original[group+step*8];++writes;
      }
    }
    for(unsigned step=0;step<10;++step)for(unsigned lane=0;lane<32;++lane) {
      /* Original ten-step lane order, before the unchanged32-lane butterfly. */
      const unsigned original_block=lane/4+step*8;
      assert(seen[step][lane/4]==1);
      assert(shared[step][lane/4]==original[original_block]);++reads;
    }
    for(unsigned step=0;step<10;++step)for(unsigned group=0;group<8;++group)
      assert(seen[step][group]==1);
  }
  assert(reads==20971520&&writes==5242880);
  printf("{\"GPU_used\":false,\"original_half_bit_patterns_per_block\":65536,\"exact_scale_reads\":%llu,\"unique_scale_writes\":%llu}\n",
      (unsigned long long)reads,(unsigned long long)writes);
}
