/* SPDX-License-Identifier: MIT */
#include "hc-local-chain.h"
#include <assert.h>
#include <stdio.h>
int main(void) {
  lie_hcr_binding b={0};b.producer.rows=2048;b.producer.hidden=2560;
  b.producer.streams=4;b.producer.used=10;b.producer.parts=3;b.producer.gate_stride=513;
  const size_t need[]={83886080,104857600,81920,20971520,4200448,
    98304,40960,32768,41943040,163840,98304};
  uintptr_t at=65536;
  for(unsigned i=0;i<11;++i) {
    b.producer.buffer[i]=(lie_qwen_hc_moe_next_buffer){(void*)at,need[i]};
    at+=(need[i]+4095)&~(uintptr_t)4095;
  }
  b.producer.buffer[10]=b.producer.buffer[5];
  const size_t extra[]={6553600,6553600,2621440,1310720,20971520};
  for(unsigned i=0;i<5;++i) {
    b.extra[i]=(lie_qwen_hmp_span){(void*)at,extra[i]};
    const size_t reserve=i==LIE_HCR_LOW_HALF?2048u*320u*4u+32768:extra[i];
    at+=(reserve+4095)&~(uintptr_t)4095;
  }
  b.producer.buffer[LIE_QWEN_HMN_SCALES].data=
    (void*)((uintptr_t)b.extra[LIE_HCR_LOW_HALF].data+2048u*320u*4u);
  assert(lie_hcr_valid(&b));
  lie_qwen_hmp_binding m;lie_qwen_hc_down_chain_bindings d;
  assert(lie_hcr_mix(&b,&m)&&lie_hcr_down(&b,&d));
  assert(m.span[LIE_QWEN_HMP_HALF].data==d.input);
  assert(m.span[LIE_QWEN_HMP_HALF].bytes==10485760&&d.input_bytes==41943040);
  unsigned refused=0;
  for(unsigned i=0;i<5;++i) {
    lie_hcr_binding bad=b;bad.extra[i].data=NULL;assert(!lie_hcr_valid(&bad));++refused;
    bad=b;--bad.extra[i].bytes;assert(!lie_hcr_valid(&bad));++refused;
    bad=b;bad.extra[i].data=(void*)(UINTPTR_MAX&~(uintptr_t)15);assert(!lie_hcr_valid(&bad));++refused;
    for(unsigned j=0;j<11;++j) {
      bad=b;bad.extra[i].data=b.producer.buffer[j].data;assert(!lie_hcr_valid(&bad));++refused;
    }
    for(unsigned j=0;j<5;++j)if(i!=j) {
      bad=b;bad.extra[i].data=b.extra[j].data;assert(!lie_hcr_valid(&bad));++refused;
    }
  }
  for(unsigned stage=0;stage<3;++stage)for(unsigned arm=0;arm<2;++arm) {
    uint64_t v[16]={0};const void *args[16];
    if(stage==0) {
      const unsigned indices[]={0,1,2,3,4,7,9,10,13,14,15};
      for(unsigned i=0;i<11;++i)v[indices[i]]=(uintptr_t)b.producer.buffer[i].data;
      v[5]=513;v[6]=10;v[8]=3;v[11]=2560;v[12]=0x358637bdu;
    } else if(stage==1) {
      v[0]=(uintptr_t)d.weights;v[1]=(uintptr_t)d.input;v[2]=(uintptr_t)d.activated;
      v[3]=320;v[4]=10240;v[5]=2048;v[6]=10240;v[7]=10240;
      v[8]=(uintptr_t)d.half;v[9]=0x3e800000u;
    } else {
      v[0]=(uintptr_t)m.span[0].data;v[1]=(uintptr_t)m.span[1].data;
      v[2]=(uintptr_t)m.span[5].data;v[3]=2048;v[4]=10240;v[5]=320;
      v[6]=(uintptr_t)m.span[2].data;v[7]=(uintptr_t)m.span[6].data;
      v[9]=(uintptr_t)m.span[3].data;v[10]=(uintptr_t)m.span[4].data;
    }
    for(unsigned i=0;i<16;++i)args[i]=&v[i];
    const unsigned gx[]={2048,5,16},gy[]={1,64,40},th[]={256,256,512};
    const unsigned actual=arm?2u:LIE_HCL_CONTROL_ARM;
    uint32_t grid[]={stage==2&&actual?32u:gx[stage],stage==2&&actual?80u:gy[stage],1};
    uint32_t block[]={stage==2&&arm?256u:th[stage],1,1};
    const unsigned count=lie_hcr_argc(stage);
    assert(!lie_hclc_graph_node(&b,stage,2,args,count,grid,block,0));++refused;
    assert(!lie_hclc_graph_node(&b,stage,UINT32_MAX,args,count,grid,block,0));++refused;
    assert(lie_hclc_graph_node(&b,stage,arm,args,count,grid,block,0));
    for(unsigned i=0;i<count;++i) {
      v[i]^=1;assert(!lie_hclc_graph_node(&b,stage,arm,args,count,grid,block,0));++refused;v[i]^=1;
      args[i]=NULL;assert(!lie_hclc_graph_node(&b,stage,arm,args,count,grid,block,0));++refused;args[i]=&v[i];
    }
    for(unsigned i=0;i<3;++i) {
      ++grid[i];assert(!lie_hclc_graph_node(&b,stage,arm,args,count,grid,block,0));++refused;--grid[i];
      ++block[i];assert(!lie_hclc_graph_node(&b,stage,arm,args,count,grid,block,0));++refused;--block[i];
    }
    assert(!lie_hclc_graph_node(&b,stage,arm,args,count,grid,block,16));++refused;
    for(unsigned n=0;n<18;++n)if(n!=count) {
      assert(!lie_hclc_graph_node(&b,stage,arm,args,n,grid,block,0));++refused;
    }
  }
  assert(!lie_hcr_valid(NULL));++refused;
  lie_hcr_binding bad=b;bad.producer.buffer[10].data=(void*)at;
  assert(!lie_hcr_valid(&bad));++refused;
  bad=b;bad.producer.buffer[LIE_QWEN_HMN_SCALES].data=(void*)at;
  assert(!lie_hcr_valid(&bad));++refused;
  bad=b;bad.extra[LIE_HCR_MIX].data=(void*)((uintptr_t)b.extra[LIE_HCR_LOW_HALF].data+1310720);
  assert(!lie_hcr_valid(&bad));++refused;
  bad=b;bad.producer.buffer[LIE_QWEN_HMN_WEIGHTS].data=
    (void*)((uintptr_t)b.extra[LIE_HCR_LOW_HALF].data+1310720);
  assert(!lie_hcr_valid(&bad));++refused;
  assert(refused==399);
  printf("{\"passed\":true,\"CPU_only\":true,\"refusals\":%u,"
    "\"raw_argument_values_per_arm\":37,\"logical_arms_checked\":2,"
    "\"control_arm\":%u,\"shared_half_arena\":true,\"inplace_inject\":true}\n",refused,LIE_HCL_CONTROL_ARM);
}
