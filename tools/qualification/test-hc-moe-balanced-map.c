/* SPDX-License-Identifier: MIT */
#include "hc-moe-balanced-map.h"
#include <assert.h>
#include <stdio.h>
int main(void) {
  unsigned native[2560]={0},candidate[2560]={0},old_wave[8]={0},new_wave[8]={0};
  unsigned assignments=0;
  for(unsigned thread=0;thread<256;++thread) {
    for(unsigned i=thread*8;i<2560;i+=2048)
      for(unsigned c=0;c<8;++c){assert(i+c<2560);++native[i+c];++old_wave[thread/32];}
    for(unsigned c=0;c<10;++c) {
      const unsigned i=c<8?lie_hbp_main(thread)+c:lie_hbp_tail(thread)+c-8;
      assert(i<2560);++candidate[i];++new_wave[thread/32];++assignments;
      assert(((c<8?lie_hbp_main(thread):lie_hbp_tail(thread))*2)%(c<8?16:4)==0);
    }
  }
  for(unsigned i=0;i<2560;++i)assert(native[i]==1&&candidate[i]==1);
  for(unsigned wave=0;wave<8;++wave) {
    assert(old_wave[wave]==(wave<2?512:256));assert(new_wave[wave]==320);
  }
  unsigned refused=0;
  for(unsigned mutant=0;mutant<4;++mutant) {
    unsigned seen[2560]={0};int good=1;
    for(unsigned t=0;t<256;++t)for(unsigned c=0;c<10;++c) {
      unsigned i=c<8?lie_hbp_main(t)+c:lie_hbp_tail(t)+c-8;
      if(c>=8) {
        if(mutant==0)i-=2;
        if(mutant==1)i+=2;
        if(mutant==2)i=2048+t+c-8;
        if(mutant==3)i=2048+(t/2)*2+c-8;
      }
      if(i>=2560||seen[i]++)good=0;
    }
    for(unsigned i=0;i<2560;++i)if(seen[i]!=1)good=0;
    assert(!good);++refused;
  }
  assert(assignments==2560&&refused==4);
  printf("{\"passed\":true,\"GPU_used\":false,\"model_inference\":false,\"output_owners\":%u,\"native_wave_values\":[512,512,256,256,256,256,256,256],\"candidate_values_each_wave\":320,\"wrong_maps_rejected\":%u}\n",assignments,refused);
}
