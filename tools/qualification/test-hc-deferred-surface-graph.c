/* SPDX-License-Identifier: MIT */
#include "hc-deferred-surface-graph.h"
#include <assert.h>
#include <stdio.h>
int main(void) {
  lie_qwen_hmp_binding b={0};b.rows=2048;b.deferred=true;
  const size_t sizes[]={6553600,1310720,83886080,32768,40960,20971520,10485760,0};
  uintptr_t at=65536;
  for(unsigned i=0;i<8;++i) {
    b.span[i]=(lie_qwen_hmp_span){(void*)at,sizes[i]};
    at+=(sizes[i]+4095)&~(uintptr_t)4095;
  }
  assert(lie_hc_deferred_surface_valid(&b));
  unsigned refusals=0;
  for(unsigned arm=0;arm<2;++arm) {
    uintptr_t v[11]={(uintptr_t)b.span[0].data,(uintptr_t)b.span[1].data,
      (uintptr_t)b.span[5].data};
    if(arm) {
      v[3]=(uintptr_t)b.span[2].data;v[4]=(uintptr_t)b.span[6].data;
      v[5]=(uintptr_t)b.span[3].data;v[6]=(uintptr_t)b.span[4].data;
    } else {
      v[3]=2048;v[4]=10240;v[5]=320;v[6]=(uintptr_t)b.span[2].data;
      v[7]=(uintptr_t)b.span[6].data;v[8]=0;
      v[9]=(uintptr_t)b.span[3].data;v[10]=(uintptr_t)b.span[4].data;
    }
    const size_t nargs=arm?7:11;
    const void *args[11];for(size_t i=0;i<nargs;++i)args[i]=&v[i];
    uint32_t grid[3]={16,40,1},block[3]={512,1,1};
    assert(lie_hds_graph_node(&b,arm,args,nargs,grid,block,0));
    for(size_t i=0;i<nargs;++i) {
      v[i]^=1;assert(!lie_hds_graph_node(&b,arm,args,nargs,grid,block,0));++refusals;v[i]^=1;
      args[i]=NULL;assert(!lie_hds_graph_node(&b,arm,args,nargs,grid,block,0));++refusals;args[i]=&v[i];
    }
    for(unsigned dim=0;dim<3;++dim) {
      ++grid[dim];assert(!lie_hds_graph_node(&b,arm,args,nargs,grid,block,0));++refusals;--grid[dim];
      ++block[dim];assert(!lie_hds_graph_node(&b,arm,args,nargs,grid,block,0));++refusals;--block[dim];
    }
    assert(!lie_hds_graph_node(&b,arm,args,nargs-1,grid,block,0));++refusals;
    assert(!lie_hds_graph_node(&b,arm,args,nargs+1,grid,block,0));++refusals;
    assert(!lie_hds_graph_node(&b,arm,args,nargs,grid,block,16));++refusals;
    assert(!lie_hds_graph_node(NULL,arm,args,nargs,grid,block,0));++refusals;
    assert(!lie_hds_graph_node(&b,arm,NULL,nargs,grid,block,0));++refusals;
    assert(!lie_hds_graph_node(&b,arm,args,nargs,NULL,block,0));++refusals;
    assert(!lie_hds_graph_node(&b,arm,args,nargs,grid,NULL,0));++refusals;
  }
  assert(refusals==62);
  printf("{\"passed\":true,\"CPU_only\":true,\"graph_refusals\":%u,\"GPU_used\":false}\n",refusals);
}
