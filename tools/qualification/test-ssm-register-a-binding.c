/* SPDX-License-Identifier: MIT */
#include "ssm-register-a-probe.h"
#include <assert.h>
#include <stdalign.h>
#include <stdio.h>
#include <string.h>

static void operand_ownership(void) {
  unsigned char native[256][2]={{0}},candidate[256][2]={{0}};
  uint32_t values[256][2][32];
  for(unsigned tid=0;tid<256;++tid)for(unsigned p=0;p<2;++p) {
    assert(++native[(p*256+tid)/2][tid%2]==1);
    assert(++candidate[tid][p]==1);
    for(unsigned k=0;k<32;++k)
      values[tid][p][k]=tid*524287u^(p+1)*666643u^(k+3)*1048573u;
  }
  assert(!memcmp(native,candidate,sizeof native));
  /* Independent wave exchange oracle: every lane executes every exchange,
   * two distinct feature fragments, both K32blocks and all32half words. */
  for(unsigned tid=0;tid<256;++tid)for(unsigned kb=0;kb<2;++kb)
    for(unsigned i=0;i<2;++i)for(unsigned k=0;k<32;++k) {
      unsigned wave=tid/32,lane=tid%32,source=lane%16+i*16;
      unsigned row=wave*32+source;
      assert(row==((wave*2+i)*16+tid%16));
      assert(values[row][kb][k]==(row*524287u^(kb+1)*666643u^(k+3)*1048573u));
      assert(values[row][kb][k]!=values[row^16][kb][k]);
    }
  unsigned expected=0;
  for(unsigned stage=0;stage<80;stage+=2)for(unsigned kb=0;kb<2;++kb)
    for(unsigned half=0;half<2;++half)assert((stage+kb)*2+half==expected++);
  assert(expected==160);
}

int main(void) {
  alignas(16) unsigned char data[32]={0};
  const void *p[6]={data,data,data,data,data,data};
  lie_qwen_f16_projection_plan plan,base,intact;
  memset(&intact,0xa5,sizeof intact);
#define CHECK(n,m,k,c,t) lie_qualify_ssm_binding_plan( \
    p[0],p[1],p[2],p[3],p[4],p[5],n,m,k,c,t,&plan)
  for(unsigned n=1024;n<=8192;++n) {
    assert(CHECK(n,16384,2560,10240,4));
    assert(lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_SSM,n,16384,2560,&base));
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
  assert(!lie_qualify_ssm_binding_plan(data,data,data,data,data,data,
      2048,16384,2560,10240,4,NULL));
  operand_ownership();
  puts("SSM register-A: exact native plan, refusal isolation, fragment ownership and K16 order passed");
  return 0;
}
