/* SPDX-License-Identifier: MIT */
#include "lie/qwen_hc.h"
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

static lie_qwen_hc_down_chain_bindings valid(void) {
 return (lie_qwen_hc_down_chain_bindings){
  (const void *)(uintptr_t)0x10000000u,(const void *)(uintptr_t)0x20000000u,
  (float *)(uintptr_t)0x30000000u,(void *)(uintptr_t)0x40000000u,
  320u*10240u*2u,2048u*10240u*2u,2048u*320u*4u,2048u*320u*2u,
  2048,320,10240,4};
}
static unsigned refused;
static void reject(const lie_qwen_hc_down_chain_bindings *b) {
 lie_qwen_hc_down_chain_plan out;
 unsigned char before[sizeof out];
 memset(&out,0,sizeof out);
 out.grid_x=17;out.grid_y=19;out.threads=23;out.scale=-3.0f;
 memcpy(before,&out,sizeof out);
 assert(!lie_qwen_hc_down_fixed_surface_plan_make(b,&out));
 assert(!memcmp(&out,before,sizeof out));++refused;
}
int main(void) {
 lie_qwen_hc_down_chain_bindings b=valid();
 lie_qwen_hc_down_chain_plan out={0};
 assert(lie_qwen_hc_down_fixed_surface_plan_make(&b,&out));
 assert(out.grid_x==5&&out.grid_y==64&&out.threads==256&&out.scale==0.25f);
 reject(NULL);assert(!lie_qwen_hc_down_fixed_surface_plan_make(&b,NULL));
 for(uint32_t rows=0;rows<=8193;++rows)if(rows!=2048){b=valid();b.rows=rows;reject(&b);}
 for(unsigned i=0;i<4;++i){
  b=valid();
  if(i==0)b.weights=NULL;
  if(i==1)b.input=NULL;
  if(i==2)b.activated=NULL;
  if(i==3)b.half=NULL;
  reject(&b);
  b=valid();
  if(i==0)--b.weight_bytes;
  if(i==1)--b.input_bytes;
  if(i==2)--b.activated_bytes;
  if(i==3)--b.half_bytes;
  reject(&b);
 }
 b=valid();b.m=319;reject(&b);b=valid();b.k=10208;reject(&b);
 b=valid();b.streams=3;reject(&b);
 b=valid();b.input=b.weights;reject(&b);
 b=valid();b.half=b.activated;reject(&b);
 b=valid();b.weights=(const void *)(uintptr_t)0x10000002u;reject(&b);
 b=valid();b.input=(const void *)(uintptr_t)0x20000002u;reject(&b);
 b=valid();b.activated=(float *)(uintptr_t)0x30000002u;reject(&b);
 b=valid();b.half=(void *)(uintptr_t)0x40000001u;reject(&b);
 b=valid();b.weight_bytes=SIZE_MAX;reject(&b);
 assert(refused==8212);
 printf("{\"passed\":true,\"CPU_only\":true,\"GPU_used\":false,\"refused\":%u}\n",refused);
 return 0;
}
