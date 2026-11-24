/* SPDX-License-Identifier: MIT */
#include "indexer-reuse-graph.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
  const unsigned widths[]={1,4,8}, rows[]={2,3,4,5,6,7,8,9,511,512,513};
  unsigned refused=0,accepted=0;
  for (size_t r=0;r<sizeof rows/sizeof *rows;++r)
  for (size_t w=0;w<sizeof widths/sizeof *widths;++w)
  for (unsigned stage=0;stage<2;++stage) {
    lie_qwen_indexer_pair_binding b={
      (const float *)(uintptr_t)0x100000000ULL,
      (const void *)(uintptr_t)0x200000000ULL,
      (uint32_t *)(uintptr_t)0x300000000ULL,
      (float *)(uintptr_t)0x400000000ULL,
      (const uint32_t *)(uintptr_t)0x500000000ULL,
      (size_t)rows[r]*512*4,65600u*128u*2u,
      (size_t)rows[r]*2050*4,(size_t)rows[r]*65600*4,
      rows[r],17,4,512,2050,65600};
    unsigned char storage[9][8]={{0}};
    const void *args[9];size_t sizes[9];
    const void *values_score[]={&b.query,&b.keys,&b.scores,&b.rows,&b.position,
      &b.first_token,&b.ratio,&b.budget,&b.max_blocks};
    const void *values_mark[]={&b.mask,&b.scores,&b.position,&b.first_token,
      &b.ratio,&b.budget,&b.mask_words,&b.max_blocks};
    const size_t count=stage?8:9;
    for (size_t i=0;i<9;++i) {
      if (i==count) break;
      sizes[i]=stage?(i<3?8:4):((i<3||i==4)?8:4);
      memcpy(storage[i],stage?values_mark[i]:values_score[i],sizes[i]);
      args[i]=storage[i];
    }
    uint32_t grid[]={stage?b.rows:(b.rows+widths[w]-1)/widths[w],stage?1:257,1};
    uint32_t block[]={256,1,1};
#define VALID() lie_indexer_reuse_graph_node(&b,widths[w],stage!=0,args,count,grid,block,0)
    assert(VALID());accepted++;
    for (size_t i=0;i<count;++i) {
      for (size_t j=0;j<sizes[i];++j) {
        storage[i][j]^=1;assert(!VALID());refused++;storage[i][j]^=1;
      }
      args[i]=NULL;assert(!VALID());refused++;args[i]=storage[i];
    }
    for (unsigned i=0;i<3;++i) {
      grid[i]++;assert(!VALID());refused++;grid[i]--;
      block[i]++;assert(!VALID());refused++;block[i]--;
    }
    assert(!lie_indexer_reuse_graph_node(&b,2,stage!=0,args,count,grid,block,0));
    assert(!lie_indexer_reuse_graph_node(&b,widths[w],stage!=0,args,count-1,grid,block,0));
    assert(!lie_indexer_reuse_graph_node(&b,widths[w],stage!=0,args,count+1,grid,block,0));
    assert(!lie_indexer_reuse_graph_node(&b,widths[w],stage!=0,args,count,grid,block,16));
    assert(!lie_indexer_reuse_graph_node(NULL,widths[w],stage!=0,args,count,grid,block,0));
    assert(!lie_indexer_reuse_graph_node(&b,widths[w],stage!=0,NULL,count,grid,block,0));
    assert(!lie_indexer_reuse_graph_node(&b,widths[w],stage!=0,args,count,NULL,block,0));
    assert(!lie_indexer_reuse_graph_node(&b,widths[w],stage!=0,args,count,grid,NULL,0));
    refused+=8;
#undef VALID
  }
  unsigned edges[5][2]={{4,5},{1,2},{0,1},{3,4},{2,3}};
  assert(lie_indexer_reuse_graph_edges(edges,5));
  for (unsigned i=0;i<5;++i)for (unsigned j=0;j<2;++j) {
    const unsigned saved=edges[i][j];edges[i][j]=9;
    assert(!lie_indexer_reuse_graph_edges(edges,5));refused++;edges[i][j]=saved;
  }
  edges[0][0]=1;edges[0][1]=2;
  assert(!lie_indexer_reuse_graph_edges(edges,5));refused++;
  assert(!lie_indexer_reuse_graph_edges(NULL,5));refused++;
  assert(!lie_indexer_reuse_graph_edges(edges,4));refused++;
  printf("{\"passed\":true,\"accepted_nodes\":%u,\"refusals\":%u,\"GPU_used\":false}\n",accepted,refused);
  return 0;
}
