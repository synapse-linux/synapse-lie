/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_LOCAL_CHAINS_H
#define LIE_QUALIFY_HC_LOCAL_CHAINS_H
#include "hc-deferred-surface-graph.h"
enum { LIE_HCL_NATIVE, LIE_HCL_MATCHED_TILE, LIE_HCL_LOCAL, LIE_HCL_ARMS };
/* Private qualification only. All three arms retain the original full ABI
 * and borrowed spans; the actual block/grid must be validated before adapting
 * to the shared native argument checker. No Q8 publication is admitted. */
static inline bool lie_hcl_graph_node(const lie_qwen_hmp_binding *b, unsigned arm,
    const void *const *args, size_t nargs, const uint32_t grid[3],
    const uint32_t block[3], size_t dynamic_lds) {
  if (arm >= LIE_HCL_ARMS || !grid || !block ||
      grid[0] != (arm == LIE_HCL_NATIVE ? 16u : 32u) ||
      grid[1] != (arm == LIE_HCL_NATIVE ? 40u : 80u) ||
      grid[2] != 1 || block[0] != (arm == LIE_HCL_LOCAL ? 256u : 512u) ||
      block[1] != 1 || block[2] != 1) return false;
  const uint32_t native_grid[3] = {16, 40, 1}, native_block[3] = {512, 1, 1};
  return lie_hds_graph_node(b, false, args, nargs, native_grid, native_block,
                            dynamic_lds);
}
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_hc_local_chains(const lie_qwen_hmp_binding *, unsigned arm,
                               void *stream);
void *lie_qualify_hc_local_chains_function(unsigned arm);
#ifdef __cplusplus
}
#endif
#endif
