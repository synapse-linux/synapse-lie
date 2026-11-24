/* SPDX-License-Identifier: MIT */
#include "hc-down-fixed-surface-graph.h"
#include <assert.h>
#include <stdio.h>

static unsigned rejected;
static void reject(const lie_qwen_hc_down_chain_bindings *b,void *const *args,
 size_t count,const uint32_t *grid,const uint32_t *block,size_t lds,unsigned arm) {
 assert(!lie_hc_fixed_graph_node(b,args,count,grid,block,lds,arm));++rejected;
}
int main(void) {
 lie_qwen_hc_down_chain_bindings b={
  (const void *)(uintptr_t)0x10000000u,(const void *)(uintptr_t)0x20000000u,
  (float *)(uintptr_t)0x30000000u,(void *)(uintptr_t)0x40000000u,
  320u*10240u*2u,2048u*10240u*2u,2048u*320u*4u,2048u*320u*2u,
  2048,320,10240,4};
 int m=320,k=10240,t=2048,ldw=10240,ldx=10240;float scale=0.25f;
 void *native[]={&b.weights,&b.input,&b.activated,&m,&k,&t,&ldw,&ldx,&b.half,&scale};
 void *fixed[]={&b.weights,&b.input,&b.activated,&b.half};
 uint32_t grid[]={5,64,1},block[]={256,1,1};
 for(unsigned arm=0;arm<2;++arm) {
  void **args=arm?fixed:native;size_t count=arm?4:10;
  assert(lie_hc_fixed_graph_node(&b,args,count,grid,block,0,arm));
  reject(&b,args,0,grid,block,0,arm);
  reject(&b,args,arm?10:4,grid,block,0,arm);
  reject(&b,NULL,count,grid,block,0,arm);
  reject(NULL,args,count,grid,block,0,arm);
  reject(&b,args,count,NULL,block,0,arm);
  reject(&b,args,count,grid,NULL,0,arm);
  reject(&b,args,count,grid,block,1,arm);
  for(size_t i=0;i<count;++i) {
   void *saved=args[i];args[i]=NULL;
   reject(&b,args,count,grid,block,0,arm);args[i]=saved;
   unsigned char value[sizeof(void*)]={0};
   size_t width=arm||i<3||i==8?sizeof(void*):sizeof(int);
   memcpy(value,args[i],width);value[0]^=1;args[i]=value;
   reject(&b,args,count,grid,block,0,arm);args[i]=saved;
  }
  for(unsigned i=0;i<3;++i) {
   grid[i]^=1;reject(&b,args,count,grid,block,0,arm);grid[i]^=1;
   block[i]^=1;reject(&b,args,count,grid,block,0,arm);block[i]^=1;
  }
  b.rows=2047;reject(&b,args,count,grid,block,0,arm);b.rows=2048;
 }
 reject(&b,fixed,4,grid,block,0,2);
 assert(rejected==57);
 printf("{\"passed\":true,\"CPU_only\":true,\"GPU_used\":false,\"rejected\":%u}\n",rejected);
 return 0;
}
