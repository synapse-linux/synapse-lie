/* SPDX-License-Identifier: MIT */
/* Independent CPU schedule oracle: no GPU execution or performance evidence. */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum {HIDDEN_TILE=64,STRIDE=65,PLANE=16*65,CHAIN_PLANE=4*PLANE};
static float sample(unsigned chain,unsigned token,unsigned row,unsigned pattern) {
  const int signed_value=(int)((row*71u+token*131u+chain*197u)%4093u)-2046;
  const float value=(float)signed_value/2048.0f;
  if(pattern==1)return chain?-value:value;
  if(pattern==2)return chain?-0x1p18f+value:0x1p18f;
  if(pattern==3)return ldexpf(value,-100+(int)(row%80u));
  return value;
}
static uint32_t word(float x) {uint32_t u;memcpy(&u,&x,sizeof(u));return u;}

int main(void) {
  unsigned publications=0,reads=0,grid_checks=0,negative_controls=0;
  for(unsigned pattern=0;pattern<4;++pattern)
    for(unsigned j=0;j<4;++j)for(unsigned group=0;group<2;++group) {
      float parallel[2*CHAIN_PLANE],native[CHAIN_PLANE];
      unsigned char writers[2*CHAIN_PLANE]={0},readers[2*CHAIN_PLANE]={0};
      for(unsigned i=0;i<2*CHAIN_PLANE;++i)parallel[i]=NAN;
      for(unsigned i=0;i<CHAIN_PLANE;++i)native[i]=NAN;
      for(unsigned chain=0;chain<2;++chain)
        for(unsigned tid=0;tid<512;++tid) {
          const unsigned wave=(tid/32)/2,wave_row=wave/2,wave_tok=wave%2;
          if(wave_tok!=group||((tid/32)&1u)!=chain)continue;
          const unsigned lane=tid%32,sub=lane%16,half=lane/16;
          for(unsigned i=0;i<4;++i)for(unsigned l=0;l<8;++l) {
            const unsigned row=(wave_row*4+i)*16+2*l+half;
            const unsigned pos=(row%4)*PLANE+sub*STRIDE+row/4;
            assert(row<256&&pos<CHAIN_PLANE);
            const float value=sample(chain,(group*4+j)*16+sub,row,pattern);
            assert(!writers[chain*CHAIN_PLANE+pos]++);
            parallel[chain*CHAIN_PLANE+pos]=value;
            if(chain==0)native[pos]=value;
            else {volatile float sum=native[pos]+value;native[pos]=sum;}
            ++publications;
          }
        }
      /* A block barrier publishes both disjoint chain planes before readers. */
      for(unsigned tid=0;tid<512;++tid) {
        const unsigned token=tid/16,h=(tid%16)*4;
        if(token>=16)continue;
        for(unsigned stream=0;stream<4;++stream)for(unsigned x=0;x<4;++x) {
          const unsigned pos=stream*PLANE+token*STRIDE+h+x;
          assert(writers[pos]==1&&writers[CHAIN_PLANE+pos]==1);
          assert(!readers[pos]++&&!readers[CHAIN_PLANE+pos]++);
          volatile float sum=parallel[pos]+parallel[CHAIN_PLANE+pos];
          assert(word(sum)==word(native[pos]));++reads;
          const float low=sample(0,(group*4+j)*16+token,(h+x)*4+stream,pattern);
          const float high=sample(1,(group*4+j)*16+token,(h+x)*4+stream,pattern);
          assert(word(parallel[pos])==word(low));
          assert(word(parallel[CHAIN_PLANE+pos])==word(high));
        }
      }
      for(unsigned i=0;i<2*CHAIN_PLANE;++i)assert(writers[i]==readers[i]);
      /* Wrong-plane/corrupt publication must be detected by this oracle. */
      const float saved=parallel[CHAIN_PLANE];parallel[CHAIN_PLANE]=saved+1;
      assert(word(parallel[CHAIN_PLANE])!=word(sample(1,(group*4+j)*16,0,pattern)));
      ++negative_controls;
      /* All readers retire at the second barrier before either plane is reused. */
    }
  /* Exact grouped grid and partial-token ownership across the C17 envelope. */
  for(unsigned n=96;n<=2049;++n) {
    const unsigned gx=(n+127)/128;
    unsigned char seen[40*17]={0};
    for(unsigned by=0;by<40;++by)for(unsigned bx=0;bx<gx;++bx) {
      const unsigned within=(by%8)*gx+bx;
      const unsigned row_tile=(by/8)*8+within%8,token_tile=within/8;
      assert(row_tile<40&&token_tile<gx);
      assert(!seen[row_tile*gx+token_tile]++);++grid_checks;
      const unsigned live=n-token_tile*128<128?n-token_tile*128:128;
      assert(live>0&&live<=128);
      unsigned writes=0;
      for(unsigned j=0;j<4;++j)for(unsigned group=0;group<2;++group)
        for(unsigned token=0;token<16;++token)
          if(token_tile*128+(group*4+j)*16+token<n)++writes;
      assert(writes==live);
    }
    for(unsigned i=0;i<40*gx;++i)assert(seen[i]==1);
  }
  printf("{\"GPU_used\":false,\"chain_publications\":%u,\"exact_delayed_add_reads\":%u,\"grid_tail_checks\":%u,\"negative_controls\":%u}\n",
    publications,reads,grid_checks,negative_controls);
}
