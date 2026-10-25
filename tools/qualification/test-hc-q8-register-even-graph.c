/* SPDX-License-Identifier: MIT */
/* CPU argument/dependency refusal controls, not GPU/model evidence. */
#include "hc-q8-register-even-graph.h"
#include <assert.h>
#include <stdio.h>

static void binding(lie_qwen_hqv_binding *b, unsigned n) {
  const size_t bytes[] = {n*10240u*4,n*2560u*4,n*12u*4,10240u*4,
    4*10240u*4,n*10240u*4,n*10240u*2,n*4u*4,n*12u*4,
    320*10240u*2,10240*320u*2,n*320u*4,n*320u*2,n*2560u*4,
    n*2560u*2,((n+127u)/128u)*8u*80u*576u};
  b->rows=n;
  for(unsigned i=0;i<LIE_QWEN_HQV_COUNT;++i)
    b->span[i]=(lie_qwen_hqv_span){(void *)((uintptr_t)0x100000000ull+
        (uintptr_t)i*0x10000000ull),bytes[i]};
  b->span[LIE_QWEN_HQV_NEXT]=b->span[LIE_QWEN_HQV_INJECT];
  b->span[LIE_QWEN_HQV_MIX_HALF].data=b->span[LIE_QWEN_HQV_NORM_HALF].data;
  assert(lie_qwen_hqv_valid(b));
}

int main(void) {
  unsigned valid=0,refused=0;
  for(unsigned n=96;n<=2049;++n) {
    lie_qwen_hqv_binding b;binding(&b,n);
    const unsigned parts=3,hidden=2560;
    const float eps=1.0e-6f,scale=.25f;
    const int m=320,k=10240,rows=(int)n;
    const size_t batch=n;
#define P(slot) &b.span[LIE_QWEN_HQV_##slot].data
    const void *args[3][12]={{P(RES),P(BLOCK),P(INJECT),&parts,P(GAMMA),
      P(NORMAL),P(NORM_HALF),&hidden,&eps,P(NEXT_W),P(NEXT),P(SCALES)},
      {P(DOWN_W),P(NORM_HALF),P(LOW),&m,&k,&rows,&k,&k,P(LOW_HALF),&scale},
      {P(UP_W),P(LOW_HALF),P(MIX),&batch,P(RES),P(MIX_HALF),P(Q8),P(GAMMA),P(SCALES)}};
#undef P
    const unsigned count[]={12,10,9};
    uint32_t grid[3][3]={{n,1,1},{5,(n+31)/32,1},{(n+127)/128,40,1}};
    uint32_t block[3][3]={{256,1,1},{256,1,1},{512,1,1}};
    for(unsigned s=0;s<3;++s) {
      assert(lie_hqre_graph_node(&b,s,args[s],grid[s],block[s],0));++valid;
      if(n!=128)continue;
      for(unsigned i=0;i<count[s];++i) {
        const void *saved=args[s][i];
        args[s][i]=NULL;
        assert(!lie_hqre_graph_node(&b,s,args[s],grid[s],block[s],0));++refused;
        const unsigned char corrupt[8]={0xa5,0xa5,0xa5,0xa5,0xa5,0xa5,0xa5,0xa5};
        args[s][i]=corrupt;
        assert(!lie_hqre_graph_node(&b,s,args[s],grid[s],block[s],0));++refused;
        args[s][i]=saved;
      }
      for(unsigned dim=0;dim<3;++dim) {
        ++grid[s][dim];
        assert(!lie_hqre_graph_node(&b,s,args[s],grid[s],block[s],0));++refused;
        --grid[s][dim];++block[s][dim];
        assert(!lie_hqre_graph_node(&b,s,args[s],grid[s],block[s],0));++refused;
        --block[s][dim];
      }
      assert(!lie_hqre_graph_node(&b,s,args[s],grid[s],block[s],16));++refused;
    }
  }
  unsigned edges[5][2]={{3,4},{0,1},{4,5},{1,2},{2,3}};
  assert(lie_hqre_graph_edges(edges,5));
  assert(!lie_hqre_graph_edges(edges,4));++refused;
  for(unsigned i=0;i<5;++i) {
    const unsigned old=edges[i][1];edges[i][1]=edges[i][0];
    assert(!lie_hqre_graph_edges(edges,5));++refused;edges[i][1]=old;
  }
  edges[4][0]=edges[0][0];edges[4][1]=edges[0][1];
  assert(!lie_hqre_graph_edges(edges,5));++refused;
  printf("{\"passed\":true,\"valid_ABI_nodes\":%u,\"refusals\":%u,\"GPU_used\":false}\n",valid,refused);
}
