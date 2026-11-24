/* SPDX-License-Identifier: MIT */
#include "hc-deferred-tile-graph.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>

/* Integer provenance labels,not CPU model arithmetic. Verify all original
 * stream/token/hidden addresses and both K16 chain ownerships independently
 * of numerical evaluation. Every output must have exactly one writer. */
static bool layout(unsigned bm,unsigned corrupt_chain) {
  enum {N=2048,H=2560,M=10240};
  const unsigned hidden_tile=bm/4,stride=hidden_tile+1,plane=16*stride;
  const unsigned rows=bm/64,grid_y=M/bm;
  const unsigned operand_bytes=(bm+128)*64;
  const unsigned lds=operand_bytes>18432?operand_bytes:18432;
  assert((bm==128||bm==256)&&4*plane*sizeof(unsigned)<=lds);
  assert(lds==(bm==128?18432u:24576u));
  unsigned char *seen=calloc((size_t)N*H,1);assert(seen);
  unsigned labels[2][4*16*65];
  bool okay=true;
  size_t outputs=0;
  for(unsigned by=0;by<grid_y;++by)for(unsigned bx=0;bx<16;++bx) {
    const unsigned within=(by%8)*16+bx;
    const unsigned r=(by/8*8+within%8)*bm,t=within/8*128;
    assert(r+bm<=M&&t+128<=N);
    for(unsigned j=0;j<4;++j)for(unsigned group=0;group<2;++group) {
      for(unsigned c=0;c<2;++c)for(unsigned i=0;i<4*plane;++i)labels[c][i]=UINT32_MAX;
      for(unsigned wave_row=0;wave_row<4;++wave_row)
        for(unsigned tile=0;tile<rows;++tile)for(unsigned lane=0;lane<32;++lane)
          for(unsigned value=0;value<8;++value) {
            const unsigned row=(wave_row*rows+tile)*16+2*value+(lane>>4);
            const unsigned token=t+(group*4+j)*16+(lane&15);
            const unsigned s=row%4,h=r/4+row/4;
            const unsigned at=s*plane+(lane&15)*stride+row/4;
            const unsigned id=token*M+s*H+h;
            assert(at<4*plane&&h<H);
            for(unsigned chain=0;chain<2;++chain) {
              assert(labels[chain][at]==UINT32_MAX);
              labels[chain][at]=id*2+chain;
            }
          }
      if(corrupt_chain<2&&by==0&&bx==0&&j==0&&group==0)labels[corrupt_chain][0]^=1;
      for(unsigned tid=0;tid<512;++tid) {
        const unsigned token_local=tid/(hidden_tile/4);
        if(token_local>=16)continue;
        const unsigned h_local=(tid%(hidden_tile/4))*4;
        const unsigned token=t+(group*4+j)*16+token_local,h=r/4+h_local;
        for(unsigned x=0;x<4;++x) {
          for(unsigned stream=0;stream<4;++stream) {
            const unsigned at=stream*plane+token_local*stride+h_local+x;
            const unsigned expected=token*M+stream*H+h+x;
            for(unsigned chain=0;chain<2;++chain)if(labels[chain][at]!=expected*2+chain) {
              okay=false;goto done;
            }
          }
          const size_t output=(size_t)token*H+h+x;
          assert(output<(size_t)N*H);
          if(seen[output]++) {okay=false;goto done;}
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
  assert(layout(256,2)&&layout(128,2));
  for(unsigned chain=0;chain<2;++chain)
    assert(!layout(256,chain)&&!layout(128,chain));
  lie_qwen_hmp_binding b={0};b.rows=2048;b.deferred=true;
  const size_t sizes[]={6553600,1310720,83886080,32768,40960,20971520,10485760,0};
  uintptr_t at=65536;
  for(unsigned i=0;i<8;++i) {
    b.span[i]=(lie_qwen_hmp_span){(void*)at,sizes[i]};
    at+=(sizes[i]+4095)&~(uintptr_t)4095;
  }
  assert(lie_hc_deferred_surface_valid(&b));
  uintptr_t v[]={at,at,at,2048,10240,320,at,at,0,at,at};
  v[0]=(uintptr_t)b.span[0].data;v[1]=(uintptr_t)b.span[1].data;
  v[2]=(uintptr_t)b.span[5].data;v[6]=(uintptr_t)b.span[2].data;
  v[7]=(uintptr_t)b.span[6].data;v[9]=(uintptr_t)b.span[3].data;v[10]=(uintptr_t)b.span[4].data;
  const void *args[11];for(unsigned i=0;i<11;++i)args[i]=&v[i];
  unsigned refusals=0;
  for(unsigned arm=0;arm<2;++arm) {
    uint32_t grid[]={16,arm?80:40,1},block[]={512,1,1};
    assert(lie_hdt_graph_node(&b,arm,args,11,grid,block,0));
    for(unsigned i=0;i<11;++i) {
      v[i]^=1;assert(!lie_hdt_graph_node(&b,arm,args,11,grid,block,0));++refusals;v[i]^=1;
      args[i]=NULL;assert(!lie_hdt_graph_node(&b,arm,args,11,grid,block,0));++refusals;args[i]=&v[i];
    }
    for(unsigned d=0;d<3;++d) {
      ++grid[d];assert(!lie_hdt_graph_node(&b,arm,args,11,grid,block,0));++refusals;--grid[d];
      ++block[d];assert(!lie_hdt_graph_node(&b,arm,args,11,grid,block,0));++refusals;--block[d];
    }
    for(unsigned n=0;n<=12;++n)if(n!=11) {
      assert(!lie_hdt_graph_node(&b,arm,args,n,grid,block,0));++refusals;
    }
    assert(!lie_hdt_graph_node(&b,arm,args,11,grid,block,16));++refusals;
    assert(!lie_hdt_graph_node(NULL,arm,args,11,grid,block,0));++refusals;
    assert(!lie_hdt_graph_node(&b,arm,args,11,NULL,block,0));++refusals;
    assert(!lie_hdt_graph_node(&b,arm,args,11,grid,NULL,0));++refusals;
  }
  assert(refusals==88);
  printf("{\"passed\":true,\"CPU_only\":true,\"full_output_indices\":10485760,"
    "\"bad_chain_label_refusals\":4,\"full_ABI_refusals\":%u,\"GPU_used\":false}\n",refusals);
}
