/* SPDX-License-Identifier: MIT */
#include "hc-deferred-surface-probe.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
  lie_qwen_hmp_binding b={0};
  b.rows=2048;b.deferred=true;
  const size_t need[]={10240u*320u*2u,2048u*320u*2u,2048u*10240u*4u,
    2048u*4u*4u,10240u*4u,2048u*2560u*4u,2048u*2560u*2u,0};
  /* Opaque ranges only; this CPU test never dereferences GPU addresses. */
  uintptr_t at=0x10000;
  for(unsigned i=0;i<LIE_QWEN_HMP_COUNT;++i) {
    b.span[i]=(lie_qwen_hmp_span){(void*)at,need[i]};
    at+=(need[i]+4095u)&~(uintptr_t)4095u;
  }
  assert(lie_hc_deferred_surface_valid(&b));
  assert(!lie_hc_deferred_surface_valid(NULL));
  unsigned refusals=1;
  for(unsigned n=0;n<=8193;++n)if(n!=2048) {
    lie_qwen_hmp_binding v=b;v.rows=n;
    assert(!lie_hc_deferred_surface_valid(&v));++refusals;
  }
  lie_qwen_hmp_binding v=b;v.deferred=false;
  assert(!lie_hc_deferred_surface_valid(&v));++refusals;
  v=b;v.q8=true;assert(!lie_hc_deferred_surface_valid(&v));++refusals;
  for(unsigned i=0;i<LIE_QWEN_HMP_Q8;++i) {
    v=b;v.span[i].data=NULL;assert(!lie_hc_deferred_surface_valid(&v));++refusals;
    v=b;v.span[i].data=(void*)((uintptr_t)v.span[i].data+1u);
    assert(!lie_hc_deferred_surface_valid(&v));++refusals;
    v=b;--v.span[i].bytes;assert(!lie_hc_deferred_surface_valid(&v));++refusals;
    v=b;v.span[i].data=(void*)(UINTPTR_MAX&~(uintptr_t)15);
    assert(!lie_hc_deferred_surface_valid(&v));++refusals;
    for(unsigned j=0;j<i;++j) {
      v=b;v.span[i].data=v.span[j].data;
      assert(!lie_hc_deferred_surface_valid(&v));++refusals;
    }
  }
  lie_qwen_hc_plan p={0};
  const lie_qwen_hc_shape shape={2048,2560,4,0,0,0,320,false};
  assert(lie_qwen_hc_plan_make(LIE_QWEN_HC_MIX_DEFERRED,&shape,&p));
  assert(p.grid_x==16&&p.grid_y==40&&p.threads==512);
  /* Exact native grid bijection: same 128-token/256-feature tiles, both K16
   * chains and epilogue streams. No numerical or GPU proof is claimed. */
  unsigned char tiles[16][40]={{0}};
  unsigned visited=0;
  for(unsigned by=0;by<40;++by)for(unsigned bx=0;bx<16;++bx) {
    const unsigned within=(by%8)*16+bx;
    const unsigned row=by/8*8+within%8,token=within/8;
    assert(row<40&&token<16&&!tiles[token][row]);tiles[token][row]=1;++visited;
  }
  assert(visited==640);
  printf("{\"passed\":true,\"CPU_only\":true,\"refusals\":%u,"
         "\"tile_bijection\":%u,\"GPU_used\":false}\n",refusals,visited);
  return 0;
}
