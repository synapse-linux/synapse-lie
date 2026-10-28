/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_INDEXER_REUSE_GRAPH_H
#define LIE_QUALIFY_INDEXER_REUSE_GRAPH_H
#include "lie/qwen_indexer_pair.h"
#include <string.h>

/* Host copies of captured arguments only; never dereference device pointers. */
static inline bool lie_indexer_reuse_graph_node(
    const lie_qwen_indexer_pair_binding *b, unsigned width, bool mark,
    const void *const *args, size_t nargs, const uint32_t grid[3],
    const uint32_t block[3], size_t dynamic_lds) {
  lie_qwen_indexer_plan plan;
  if (!b || (width!=1 && width!=4 && width!=8) || !args || !grid || !block ||
      sizeof(void *)!=8 || nargs!=(mark?8u:9u) || dynamic_lds ||
      !lie_qwen_indexer_float_carry_plan_make(b,&plan) ||
      block[0]!=256 || block[1]!=1 || block[2]!=1 || grid[2]!=1 ||
      grid[0]!=(mark?b->rows:(b->rows+width-1u)/width) ||
      grid[1]!=(mark?1u:(b->max_blocks+255u)/256u)) return false;
#define LIE_IX_ARG(i,field) \
  (args[i] && memcmp(args[i],&b->field,sizeof(b->field))==0)
  bool valid;
  if (mark) {
    valid=LIE_IX_ARG(0,mask) && LIE_IX_ARG(1,scores) &&
      LIE_IX_ARG(2,position) && LIE_IX_ARG(3,first_token) &&
      LIE_IX_ARG(4,ratio) && LIE_IX_ARG(5,budget) &&
      LIE_IX_ARG(6,mask_words) && LIE_IX_ARG(7,max_blocks);
  } else {
    valid=LIE_IX_ARG(0,query) && LIE_IX_ARG(1,keys) &&
      LIE_IX_ARG(2,scores) && LIE_IX_ARG(3,rows) &&
      LIE_IX_ARG(4,position) && LIE_IX_ARG(5,first_token) &&
      LIE_IX_ARG(6,ratio) && LIE_IX_ARG(7,budget) && LIE_IX_ARG(8,max_blocks);
  }
#undef LIE_IX_ARG
  return valid;
}

static inline bool lie_indexer_reuse_graph_edges(const unsigned (*edges)[2],
                                                size_t count) {
  if (!edges || count!=5) return false;
  unsigned seen=0;
  for (size_t i=0;i<count;++i) {
    const unsigned from=edges[i][0],to=edges[i][1];
    if (from>=5 || to!=from+1 || (seen&(1u<<from))) return false;
    seen|=1u<<from;
  }
  return seen==31u;
}
#endif
