/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_LOCAL_CHAIN_H
#define LIE_QUALIFY_HC_LOCAL_CHAIN_H
#include "hc-register-chain.h"
#include "hc-local-chains-probe.h"
#if !defined(LIE_HCL_CONTROL_ARM) || (LIE_HCL_CONTROL_ARM != 0 && LIE_HCL_CONTROL_ARM != 1)
#error "Select exactly the native or matched HC control at build time"
#endif
/* Reuse the original complete-chain loans, widths, aliases and stage checks.
 * Logical arm0 is the compile-time control; arm1 is always local-chain2. */
static inline bool lie_hclc_graph_node(const lie_hcr_binding *b, unsigned stage,
    unsigned arm, const void *const *args, size_t count, const uint32_t grid[3],
    const uint32_t block[3], size_t dynamic_lds) {
  if(arm>1)return false;
  if(stage!=2)return lie_hcr_graph_node(b,stage,args,count,grid,block,dynamic_lds);
  lie_qwen_hmp_binding mix;
  if(!lie_hcr_mix(b,&mix))return false;
  return lie_hcl_graph_node(&mix,arm?LIE_HCL_LOCAL:LIE_HCL_CONTROL_ARM,
                            args,count,grid,block,dynamic_lds);
}
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_hc_local_chain(const lie_hcr_binding *,unsigned,void *);
#ifdef __cplusplus
}
#endif
#define LIE_HCR_FIXTURE_LAUNCH lie_qualify_hc_local_chain
#define LIE_HCR_FIXTURE_GRAPH lie_hclc_graph_node
#endif
