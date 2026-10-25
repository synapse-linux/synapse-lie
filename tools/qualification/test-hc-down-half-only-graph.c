/* SPDX-License-Identifier: MIT */
#include "hc-down-half-only-graph.h"
#include <assert.h>
#include <stdio.h>
int main(void) {
 unsigned rejected=0,valid=0;
 for(unsigned n=96;n<=8192;++n) {
  lie_qwen_hc_down_chain_bindings b={(void*)(uintptr_t)0x10000,
   (void*)(uintptr_t)0x10000000,(float*)(uintptr_t)0x20000000,
   (void*)(uintptr_t)0x30000000,320u*10240u*2u,(size_t)n*10240*2,
   (size_t)n*320*4,(size_t)n*320*2,n,320,10240,4};
  uint64_t values[10]={(uintptr_t)b.weights,(uintptr_t)b.input,
   (uintptr_t)b.activated,320,10240,n,10240,10240,(uintptr_t)b.half,0};
  const float scale=.25f;memcpy(&values[9],&scale,4);
  void *args[10];for(unsigned i=0;i<10;++i)args[i]=&values[i];
  uint32_t grid[3]={5,(n+31)/32,1},block[3]={256,1,1};
  assert(lie_hc_half_graph_node(&b,args,10,grid,block,0));++valid;
  if(n!=2048)continue;
#define REJECT(expr) do { assert(!(expr));++rejected; } while(0)
  for(unsigned i=0;i<10;++i) {
   uint64_t old=values[i];values[i]^=1;
   REJECT(lie_hc_half_graph_node(&b,args,10,grid,block,0));values[i]=old;
   args[i]=NULL;REJECT(lie_hc_half_graph_node(&b,args,10,grid,block,0));args[i]=&values[i];
  }
  for(unsigned i=0;i<3;++i) {
   ++grid[i];REJECT(lie_hc_half_graph_node(&b,args,10,grid,block,0));--grid[i];
   ++block[i];REJECT(lie_hc_half_graph_node(&b,args,10,grid,block,0));--block[i];
  }
  REJECT(lie_hc_half_graph_node(&b,args,9,grid,block,0));
  REJECT(lie_hc_half_graph_node(&b,args,11,grid,block,0));
  REJECT(lie_hc_half_graph_node(&b,args,10,grid,block,4));
  REJECT(lie_hc_half_graph_node(NULL,args,10,grid,block,0));
  REJECT(lie_hc_half_graph_node(&b,NULL,10,grid,block,0));
  REJECT(lie_hc_half_graph_node(&b,args,10,NULL,block,0));
  REJECT(lie_hc_half_graph_node(&b,args,10,grid,NULL,0));
  b.activated=(float*)b.half;REJECT(lie_hc_half_graph_node(&b,args,10,grid,block,0));
#undef REJECT
 }
 printf("HC full graph ABI: %u row geometries, %u rejecting controls; no GPU execution\n",valid,rejected);
}
