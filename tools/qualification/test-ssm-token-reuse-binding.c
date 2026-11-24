/* SPDX-License-Identifier: MIT */
#include "ssm-token-reuse-probe.h"
#include <assert.h>
#include <stdalign.h>
#include <stdio.h>
#include <string.h>

static void ownership(void) {
  /* Independent logical transpose ownership: each of two complete-wave
   * cohorts uses eight disjoint 32-token x 36-float slices. Exhaustively
   * require one producer/store owner per feature/token and a native boundary
   * every32tokens; this is not a GPU arithmetic or timing test. */
  unsigned char covered[256][256]={{0}};
  for(unsigned cohort=0;cohort<2;++cohort) {
    unsigned slices=0;
    for(unsigned local=0;local<8;++local) {
      unsigned wave=cohort*8+local;
      unsigned row0=(wave/2)*32,token0=(wave%2)*128;
      assert(!(slices&(1u<<(wave%8))));slices|=1u<<(wave%8);
      for(unsigned j=0;j<128;j+=32) {
        assert((token0+j)%32==0);
        for(unsigned t=0;t<32;++t)for(unsigned r=0;r<32;++r) {
          assert(row0+r<256&&token0+j+t<256);
          assert(++covered[token0+j+t][row0+r]==1);
        }
      }
    }
    assert(slices==255);
  }
  for(unsigned t=0;t<256;++t)for(unsigned r=0;r<256;++r)
    assert(covered[t][r]==1);
  assert(8u*32*36*sizeof(float)==36864);
  assert(2u*(256+256)*32*sizeof(uint16_t)==65536);
}

int main(void) {
  alignas(16) unsigned char data[32]={0};
  const void *p[6]={data,data,data,data,data,data};
  lie_qwen_f16_projection_plan plan,base,intact;
  memset(&intact,0xa5,sizeof intact);
#define CHECK(n,m,k,c,t) lie_qualify_ssm_token_reuse_binding_plan( \
    p[0],p[1],p[2],p[3],p[4],p[5],n,m,k,c,t,&plan)
  for(unsigned n=1024;n<=8192;++n) {
    assert(CHECK(n,16384,2560,10240,4));
    assert(lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_SSM,n,16384,2560,&base));
    assert(plan.threads==512&&plan.grid_x==(n+255)/256&&plan.grid_y==64);
    plan.threads=base.threads;plan.grid_x=base.grid_x;
    assert(!memcmp(&plan,&base,sizeof plan));
  }
#define REFUSE(n,m,k,c,t) do {plan=intact;assert(!CHECK(n,m,k,c,t)); \
    assert(!memcmp(&plan,&intact,sizeof plan));} while(0)
  REFUSE(0,16384,2560,10240,4);REFUSE(1023,16384,2560,10240,4);
  REFUSE(8193,16384,2560,10240,4);REFUSE(UINT32_MAX,16384,2560,10240,4);
  REFUSE(2048,16383,2560,10240,4);REFUSE(2048,16384,2528,10240,4);
  REFUSE(2048,16384,2560,10239,4);REFUSE(2048,16384,2560,10240,3);
  for(unsigned i=0;i<6;++i) {
    p[i]=NULL;REFUSE(2048,16384,2560,10240,4);
    p[i]=data+1;REFUSE(2048,16384,2560,10240,4);p[i]=data;
  }
  assert(!lie_qualify_ssm_token_reuse_binding_plan(data,data,data,data,data,data,
      2048,16384,2560,10240,4,NULL));
  ownership();
  puts("SSM token reuse: launch refusals, untouched outputs, complete transpose ownership passed");
  return 0;
}
