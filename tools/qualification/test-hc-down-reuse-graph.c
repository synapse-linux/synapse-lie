/* SPDX-License-Identifier: MIT */
#include "hc-down-reuse-graph.h"
#include "hc-graph-comparison.h"
#include <assert.h>
#include <stdio.h>
int main(void){
 unsigned refused=0;
 lie_qwen_hc_down_chain_bindings b={(void*)(uintptr_t)0x10000000,(void*)(uintptr_t)0x20000000,
  (float*)(uintptr_t)0x30000000,(void*)(uintptr_t)0x40000000,
  320u*10240*2,2048u*10240*2,2048u*320*4,2048u*320*2,2048,320,10240,4};
 void* args[]={&b.weights,&b.input,&b.activated,&b.half};
 uint32_t block[]={256,1,1};
 for(unsigned arm=0;arm<2;++arm){
  lie_hcd_reuse_plan p;assert(lie_hcd_reuse_plan_make(&b,arm?LIE_HCD_CANDIDATE:LIE_HCD_CONTROL,&p));
  uint32_t grid[]={p.grid_x,p.grid_y,1};
  assert(lie_hcd_reuse_graph_node(&b,args,4,grid,block,0,arm));
#define REJECT(B,A,C,G,T,L,V) do{assert(!lie_hcd_reuse_graph_node(B,A,C,G,T,L,V));++refused;}while(0)
  REJECT(NULL,args,4,grid,block,0,arm);REJECT(&b,NULL,4,grid,block,0,arm);
  REJECT(&b,args,4,NULL,block,0,arm);REJECT(&b,args,4,grid,NULL,0,arm);
  REJECT(&b,args,4,grid,block,1,arm);REJECT(&b,args,10,grid,block,0,arm);
  REJECT(&b,args,0,grid,block,0,arm);REJECT(&b,args,4,grid,block,0,2);
  for(unsigned i=0;i<4;++i){
   void* saved=args[i];args[i]=NULL;REJECT(&b,args,4,grid,block,0,arm);args[i]=saved;
   unsigned char bad[sizeof(void*)];memcpy(bad,args[i],sizeof bad);bad[0]^=1;args[i]=bad;
   REJECT(&b,args,4,grid,block,0,arm);args[i]=saved;
  }
  for(unsigned i=0;i<3;++i){grid[i]^=1;REJECT(&b,args,4,grid,block,0,arm);grid[i]^=1;
   block[i]^=1;REJECT(&b,args,4,grid,block,0,arm);block[i]^=1;}
  b.rows=2047;REJECT(&b,args,4,grid,block,0,arm);b.rows=2048;
 }
 assert(lie_hc_graph_comparison_valid("a","b",4,4,true,LIE_HC_GRAPH_FOUR_POINTER_VARIANTS));
 assert(!lie_hc_graph_comparison_valid("a","a",4,4,true,LIE_HC_GRAPH_FOUR_POINTER_VARIANTS));
 assert(!lie_hc_graph_comparison_valid("a","b",10,4,true,LIE_HC_GRAPH_FOUR_POINTER_VARIANTS));
 assert(!lie_hc_graph_comparison_valid("a","b",4,4,true,LIE_HC_GRAPH_DISTINCT_VARIANTS));
 assert(!lie_hc_graph_comparison_valid("a","b",4,4,true,LIE_HC_GRAPH_IDENTICAL_CONTROL));
 assert(lie_hc_graph_comparison_valid("a","b",10,4,true,LIE_HC_GRAPH_DISTINCT_VARIANTS));
 assert(lie_hc_graph_comparison_valid("a","a",10,10,true,LIE_HC_GRAPH_IDENTICAL_CONTROL));
 printf("{\"passed\":true,\"GPU_used\":false,\"comparison\":[%u,%u],\"refused\":%u,\"legacy_policy_preserved\":true}\n",(unsigned)LIE_HCD_CONTROL,(unsigned)LIE_HCD_CANDIDATE,refused);
}
