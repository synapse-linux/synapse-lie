/* SPDX-License-Identifier: MIT */
#include "output-fixed-graph.h"
#include <assert.h>
#include <stdio.h>
int main(void) {
  lie_output_q8_graph_binding b={(void *)(uintptr_t)0x100000000ULL,
    (void *)(uintptr_t)0x200000000ULL,(void *)(uintptr_t)0x300000000ULL,2048};
  unsigned char values[12][72]={{0}};
  const void *args[12];
  const uint64_t words[11]={(uintptr_t)b.weights,(uintptr_t)b.input,(uintptr_t)b.output,2048,2560,6144,0,0,0,0,0};
  for(unsigned i=0;i<12;++i) { args[i]=values[i];if(i<11)memcpy(values[i],&words[i],8); }
  uint32_t grid[3]={16,10,1},block[3]={256,1,1};unsigned refused=0;
  for(unsigned variant=0;variant<3;++variant) {
    const unsigned count=variant?3:12;
#define VALID() lie_output_fixed_graph_node(&b,args,count,grid,block,0,variant)
    assert(VALID());
    for(unsigned i=0;i<count;++i) {
      for(unsigned j=0;j<(i==11?72u:8u);++j) {
        values[i][j]^=1;assert(!VALID());values[i][j]^=1;++refused;
      }
      args[i]=NULL;assert(!VALID());args[i]=values[i];++refused;
    }
    for(unsigned i=0;i<3;++i) {
      grid[i]++;assert(!VALID());grid[i]--;++refused;
      block[i]++;assert(!VALID());block[i]--;++refused;
    }
    assert(!lie_output_fixed_graph_node(&b,args,count-1,grid,block,0,variant));
    assert(!lie_output_fixed_graph_node(&b,args,count+1,grid,block,0,variant));
    assert(!lie_output_fixed_graph_node(&b,args,count,grid,block,16,variant));
    assert(!lie_output_fixed_graph_node(NULL,args,count,grid,block,0,variant));
    assert(!lie_output_fixed_graph_node(&b,NULL,count,grid,block,0,variant));
    assert(!lie_output_fixed_graph_node(&b,args,count,NULL,block,0,variant));
    assert(!lie_output_fixed_graph_node(&b,args,count,grid,NULL,0,variant));
    refused+=7;
    if(variant) { b.rows=2049;assert(!VALID());b.rows=2048;++refused; }
    assert(VALID());
#undef VALID
  }
  assert(!lie_output_fixed_graph_node(&b,args,3,grid,block,0,3));++refused;
  printf("{\"GPU_used\":false,\"actual_native_and_compact_frame_mutants\":%u}\n",refused);
}
