/* SPDX-License-Identifier: MIT */
#include "hc-local-chains-probe.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

/* Integer provenance, not CPU inference. Every actual wave accumulator owns
 * the same two ordered K16 chains; each gate and mixed output has one writer.
 * Deliberate wrong half-lane/stream/order mappings must be refused. */
static bool layout(unsigned arm, unsigned corrupt) {
  enum { N=2048, H=2560, M=10240 };
  const unsigned bm=arm==LIE_HCL_NATIVE?256:128;
  const unsigned bn=arm==LIE_HCL_NATIVE?128:64;
  const unsigned threads=arm==LIE_HCL_LOCAL?256:512;
  const unsigned split=arm!=LIE_HCL_LOCAL;
  const unsigned ht=bm/4,stride=ht+1,plane=16*stride,rows=bm/64,tt=bn/32,gx=N/bn;
  unsigned char *seen=calloc((size_t)N*H,1);assert(seen);
  uint64_t gates[4*16*65];
  unsigned chain[2][4*16*65];
  bool okay=true;
  size_t outputs=0;
  for(unsigned by=0;by<M/bm;++by)for(unsigned bx=0;bx<gx;++bx) {
    const unsigned within=(by%8)*gx+bx;
    const unsigned r=(by/8*8+within%8)*bm,t=within/8*bn;
    assert(r+bm<=M&&t+bn<=N);
    for(unsigned j=0;j<tt;++j)for(unsigned group=0;group<2;++group) {
      for(unsigned i=0;i<4*plane;++i) {
        gates[i]=UINT64_MAX;chain[0][i]=chain[1][i]=UINT32_MAX;
      }
      for(unsigned wave=0;wave<threads/32;++wave) {
        const unsigned logical_wave=wave/(split?2:1),c=wave%2;
        const unsigned wr=logical_wave/2,wt=logical_wave%2;
        if(wt!=group)continue;
        for(unsigned tile=0;tile<rows;++tile)for(unsigned lane=0;lane<32;++lane)
          for(unsigned l=0;l<8;++l) {
            const unsigned row=(wr*rows+tile)*16+2*l+(lane>>4);
            const unsigned stream=row%4,hidden=r/4+row/4;
            const unsigned token=t+(group*tt+j)*16+(lane&15);
            const unsigned at=stream*plane+(lane&15)*stride+row/4;
            const unsigned id=token*M+stream*H+hidden;
            assert(at<4*plane&&hidden<H);
            if(split) {
              assert(chain[c][at]==UINT32_MAX);chain[c][at]=id*2+c;
            } else {
              assert(gates[at]==UINT64_MAX);
              /* Low in the high word, high in the low word preserves the
               * ordered provenance pair; this is not floating-point math. */
              gates[at]=((uint64_t)(id*2)<<32)|(id*2+1);
            }
          }
      }
      if(split)for(unsigned stream=0;stream<4;++stream)
        for(unsigned token=0;token<16;++token)for(unsigned hidden=0;hidden<ht;++hidden) {
          const unsigned at=stream*plane+token*stride+hidden;
          assert(chain[0][at]!=UINT32_MAX&&chain[1][at]!=UINT32_MAX);
          gates[at]=((uint64_t)chain[0][at]<<32)|chain[1][at];
        }
      if(corrupt<4&&by==0&&bx==0&&j==0&&group==0) {
        if(corrupt==0)gates[0]^=UINT64_C(1)<<32;
        if(corrupt==1)gates[0]^=UINT64_C(1);
        if(corrupt==2)gates[0]=(gates[0]<<32)|(gates[0]>>32);
        if(corrupt==3)gates[0]=gates[plane];
      }
      for(unsigned tid=0;tid<threads;++tid) {
        const unsigned ti=tid/(ht/4);if(ti>=16)continue;
        const unsigned hl=(tid%(ht/4))*4,token=t+(group*tt+j)*16+ti,h=r/4+hl;
        for(unsigned x=0;x<4;++x) {
          for(unsigned stream=0;stream<4;++stream) {
            const unsigned at=stream*plane+ti*stride+hl+x;
            const unsigned id=token*M+stream*H+h+x;
            const uint64_t expected=((uint64_t)(id*2)<<32)|(id*2+1);
            if(gates[at]!=expected){okay=false;goto done;}
          }
          const size_t at=(size_t)token*H+h+x;
          if(at>=(size_t)N*H||seen[at]++){okay=false;goto done;}
          ++outputs;
        }
      }
    }
  }
  if(outputs!=(size_t)N*H)okay=false;
  for(size_t i=0;i<(size_t)N*H;++i)if(seen[i]!=1)okay=false;
done:
  free(seen);return okay;
}
int main(void) {
  for(unsigned arm=0;arm<LIE_HCL_ARMS;++arm) {
    assert(layout(arm,4));
    for(unsigned bad=0;bad<4;++bad)assert(!layout(arm,bad));
  }
  lie_qwen_hmp_binding b={0};b.rows=2048;b.deferred=true;
  const size_t sizes[]={6553600,1310720,83886080,32768,40960,20971520,10485760,0};
  uintptr_t at=65536;
  for(unsigned i=0;i<8;++i) {
    b.span[i]=(lie_qwen_hmp_span){(void*)at,sizes[i]};
    at+=(sizes[i]+4095)&~(uintptr_t)4095;
  }
  uintptr_t v[11]={(uintptr_t)b.span[0].data,(uintptr_t)b.span[1].data,
    (uintptr_t)b.span[5].data,2048,10240,320,(uintptr_t)b.span[2].data,
    (uintptr_t)b.span[6].data,0,(uintptr_t)b.span[3].data,(uintptr_t)b.span[4].data};
  const void *args[11];for(unsigned i=0;i<11;++i)args[i]=&v[i];
  unsigned refusals=0;
  for(unsigned arm=0;arm<LIE_HCL_ARMS;++arm) {
    uint32_t grid[]={arm==LIE_HCL_NATIVE?16:32,arm==LIE_HCL_NATIVE?40:80,1};
    uint32_t block[]={arm==LIE_HCL_LOCAL?256:512,1,1};
    assert(lie_hcl_graph_node(&b,arm,args,11,grid,block,0));
    for(unsigned i=0;i<11;++i) {
      v[i]^=1;assert(!lie_hcl_graph_node(&b,arm,args,11,grid,block,0));++refusals;v[i]^=1;
      args[i]=NULL;assert(!lie_hcl_graph_node(&b,arm,args,11,grid,block,0));++refusals;args[i]=&v[i];
    }
    for(unsigned d=0;d<3;++d) {
      ++grid[d];assert(!lie_hcl_graph_node(&b,arm,args,11,grid,block,0));++refusals;--grid[d];
      ++block[d];assert(!lie_hcl_graph_node(&b,arm,args,11,grid,block,0));++refusals;--block[d];
    }
    for(unsigned n=0;n<=12;++n)if(n!=11) {
      assert(!lie_hcl_graph_node(&b,arm,args,n,grid,block,0));++refusals;
    }
    assert(!lie_hcl_graph_node(&b,arm,args,11,grid,block,16));++refusals;
    assert(!lie_hcl_graph_node(NULL,arm,args,11,grid,block,0));++refusals;
    assert(!lie_hcl_graph_node(&b,arm,args,11,NULL,block,0));++refusals;
    assert(!lie_hcl_graph_node(&b,arm,args,11,grid,NULL,0));++refusals;
    assert(!lie_hcl_graph_node(&b,3,args,11,grid,block,0));++refusals;
    assert(!lie_hcl_graph_node(&b,UINT32_MAX,args,11,grid,block,0));++refusals;
  }
  assert(refusals==138);
  printf("{\"passed\":true,\"CPU_only\":true,\"GPU_used\":false,"
    "\"full_output_indices\":15728640,\"bad_chain_maps\":12,\"graph_refusals\":%u}\n",refusals);
}
