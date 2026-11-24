/* SPDX-License-Identifier: MIT */
#include "../../kernels/hip/qwen_flash/hc_register_epilogue_map.h"
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>

/* Integer provenance only. No CPU model forward or floating-point oracle.
 * Construct native WMMA lane labels independently, then check every stream,
 * high/low chain, output owner and destination of the proposed publication. */
static bool layout(unsigned fault) {
  enum { N=2048,H=2560,M=10240,STRIDE=65,PLANE=16*65 };
  unsigned char *seen=calloc((size_t)N*H,1);assert(seen);
  uint32_t high[4*PLANE],low[32][8];
  size_t outputs=0;
  bool okay=true;
  for(unsigned by=0;by<40;++by)for(unsigned bx=0;bx<16;++bx) {
    const unsigned within=(by%8)*16+bx;
    const unsigned r=(by/8*8+within%8)*256,t=within/8*128;
    for(unsigned j=0;j<4;++j)for(unsigned group=0;group<2;++group) {
      for(unsigned p=0;p<4*PLANE;++p)high[p]=UINT32_MAX;
      for(unsigned wr=0;wr<4;++wr)for(unsigned i=0;i<4;++i)
        for(unsigned lane=0;lane<32;++lane)for(unsigned l=0;l<8;++l) {
          const unsigned row=(wr*4+i)*16+2*l+(lane>>4);
          const unsigned token=t+(group*4+j)*16+(lane&15);
          const unsigned stream=row%4,h=r/4+row/4;
          const unsigned at=stream*PLANE+(lane&15)*STRIDE+row/4;
          assert(high[at]==UINT32_MAX);
          high[at]=(token*M+stream*H+h)*2+1;
        }
      for(unsigned wr=0;wr<4;++wr)for(unsigned i=0;i<4;++i) {
        for(unsigned lane=0;lane<32;++lane)for(unsigned l=0;l<8;++l) {
          const unsigned row=(wr*4+i)*16+2*l+(lane>>4);
          const unsigned token=t+(group*4+j)*16+(lane&15);
          low[lane][l]=(token*M+(row%4)*H+r/4+row/4)*2;
        }
        for(unsigned lane=0;lane<32;++lane) {
          bool writer=(lane>>4)==lie_hcr_owner_half(i);
          if(fault==4&&i==0)writer=true; /* two owners of the same output */
          if(!writer)continue;
          const unsigned token=t+(group*4+j)*16+(lane&15);
          const unsigned h_local=wr*16+i*4,h=r/4+h_local;
          for(unsigned x=0;x<4;++x) {
            for(unsigned stream=0;stream<4;++stream) {
              unsigned source=lie_hcr_source_lane(lane,stream);
              unsigned index=lie_hcr_acc_index(stream,x);
              if(fault==1)source^=16; /* wrong gate stream */
              if(fault==2)index^=1;   /* wrong even/odd accumulator */
              const unsigned at=stream*PLANE+(lane&15)*STRIDE+h_local+x;
              uint32_t upper=high[at];
              if(fault==3)upper^=1; /* incorrect K16 chain provenance */
              const uint32_t expect=(token*M+stream*H+h+x)*2;
              if(low[source][index]!=expect||upper!=expect+1) {
                okay=false;goto done;
              }
            }
            const size_t out=(size_t)token*H+h+x;
            if(out>=(size_t)N*H||seen[out]++) {okay=false;goto done;}
            ++outputs;
          }
        }
      }
    }
  }
  if(outputs!=(size_t)N*H)okay=false;
  for(size_t p=0;p<(size_t)N*H;++p)if(seen[p]!=1)okay=false;
done:
  free(seen);return okay;
}
int main(void) {
  assert(layout(0));
  for(unsigned fault=1;fault<=4;++fault)assert(!layout(fault));
  puts("{\"passed\":true,\"CPU_only\":true,\"full_output_indices\":5242880,"
       "\"chain_stream_provenance_checks\":41943040,\"bad_mapping_refusals\":4,"
       "\"GPU_used\":false}");
}
