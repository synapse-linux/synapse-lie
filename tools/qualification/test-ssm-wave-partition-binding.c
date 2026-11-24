/* SPDX-License-Identifier: MIT */
/* Coordinate/ordering and refusal proof only; no GPU arithmetic or timing. */
#include "ssm-wave-partition-probe.h"
#include <assert.h>
#include <stdalign.h>
#include <stdio.h>
#include <string.h>

static void coordinates(void) {
  unsigned char native[128][256]={{0}}, candidate[128][256]={{0}};
  const unsigned wm[2]={8,4}, wn[2]={1,2};
  for (unsigned arm=0;arm<2;arm++) {
    const unsigned row_tiles=16/wm[arm], token_tiles=8/wn[arm];
    for (unsigned wave=0;wave<8;wave++)
      for (unsigned i=0;i<row_tiles;i++)
        for (unsigned j=0;j<token_tiles;j++)
          for (unsigned lane=0;lane<32;lane++)
            for (unsigned l=0;l<8;l++) {
              const unsigned row=(wave/wn[arm]*row_tiles+i)*16+2*l+lane/16;
              const unsigned token=(wave%wn[arm]*token_tiles+j)*16+lane%16;
              assert(row<256 && token<128);
              unsigned char *at=arm ? &candidate[token][row] : &native[token][row];
              assert(++*at==1);
            }
    /* The wave-local32x32 convolution transpose still partitions every
     * output exactly once, with unchanged32-token boundary ownership. */
    unsigned char transposed[128][256]={{0}};
    for (unsigned wave=0;wave<8;wave++)
      for (unsigned i=0;i<row_tiles;i+=2)
        for (unsigned j=0;j<token_tiles;j+=2)
          for (unsigned t=0;t<32;t++)
            for (unsigned c=0;c<32;c++) {
              unsigned row=(wave/wn[arm]*row_tiles+i)*16+c;
              unsigned token=(wave%wn[arm]*token_tiles+j)*16+t;
              assert(++transposed[token][row]==1);
              assert(token%32==t);
            }
    assert(!memcmp(transposed,native,sizeof native));
  }
  assert(!memcmp(native,candidate,sizeof native));
  unsigned ordered=0;
  for (unsigned stage=0;stage<80;stage+=2)
    for (unsigned kb=0;kb<2;kb++)
      for (unsigned half=0;half<2;half++) assert((stage+kb)*2+half==ordered++);
  assert(ordered==160);
}

int main(void) {
  alignas(16) unsigned char data[32]={0};
  const void *p[6]={data,data,data,data,data,data};
  lie_qwen_f16_projection_plan plan,base,intact;
  memset(&intact,0xa5,sizeof intact);
#define CHECK(n,m,k,c,t) lie_qualify_ssm_binding_plan( \
    p[0],p[1],p[2],p[3],p[4],p[5],n,m,k,c,t,&plan)
  for (unsigned n=1024;n<=8192;n++) {
    assert(CHECK(n,16384,2560,10240,4));
    assert(lie_qwen_f16_projection_plan_make(LIE_QWEN_F16_SSM,n,16384,2560,&base));
    assert(!memcmp(&plan,&base,sizeof plan));
  }
#define REFUSE(n,m,k,c,t) do {plan=intact;assert(!CHECK(n,m,k,c,t)); \
    assert(!memcmp(&plan,&intact,sizeof plan));} while(0)
  REFUSE(0,16384,2560,10240,4); REFUSE(1023,16384,2560,10240,4);
  REFUSE(8193,16384,2560,10240,4); REFUSE(UINT32_MAX,16384,2560,10240,4);
  REFUSE(2048,16383,2560,10240,4); REFUSE(2048,16384,2528,10240,4);
  REFUSE(2048,16384,2560,10239,4); REFUSE(2048,16384,2560,10240,3);
  for (unsigned i=0;i<6;i++) {
    p[i]=NULL; REFUSE(2048,16384,2560,10240,4);
    p[i]=data+1; REFUSE(2048,16384,2560,10240,4); p[i]=data;
  }
  assert(!lie_qualify_ssm_binding_plan(data,data,data,data,data,data,
      2048,16384,2560,10240,4,NULL));
  coordinates();
  puts("SSM wave partition: complete coordinates, native K order, transpose and refusals pass; no GPU work");
  return 0;
}
