/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_OUTPUT_FIXED_GRAPH_H
#define LIE_QUALIFICATION_OUTPUT_FIXED_GRAPH_H
#include "output-q8-address-graph.h"

/* Check function identity before passing its actual 3/12-argument frame here. */
static inline bool lie_output_fixed_graph_node(const lie_output_q8_graph_binding *b,
    const void *const *args, size_t count, const uint32_t grid[3],
    const uint32_t block[3], size_t dynamic_lds, unsigned variant) {
  if (variant > 2) return false;
  if (variant == 0)
    return lie_output_q8_graph_node(b,args,count,grid,block,dynamic_lds);
  if (!lie_output_q8_graph_binding_valid(b) || b->rows != 2048 || !args || count != 3 ||
      !grid || !block || dynamic_lds || grid[0] != 16 || grid[1] != 10 || grid[2] != 1 ||
      block[0] != 256 || block[1] != 1 || block[2] != 1) return false;
  const uintptr_t words[3] = {(uintptr_t)b->weights,(uintptr_t)b->input,(uintptr_t)b->output};
  for (unsigned i=0;i<3;++i)
    if (!args[i] || memcmp(args[i],&words[i],8)) return false;
  return true;
}
#endif
