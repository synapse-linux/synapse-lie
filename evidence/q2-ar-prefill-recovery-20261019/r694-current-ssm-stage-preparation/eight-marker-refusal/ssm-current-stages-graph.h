/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_SSM_CURRENT_STAGES_GRAPH_H
#define LIE_QUALIFICATION_SSM_CURRENT_STAGES_GRAPH_H
#include "ssm-current-stages-probe.h"
/* Verify the actual additional argument before applying the unchanged12-arg
 * native pointer/value/layout checker. Retained runtime nodes are not edited. */
static inline bool lie_ssm_current_stages_graph_node(const lie_scm_binding *b,
    const uint64_t *stamps,size_t words,unsigned arm,unsigned stage,
    const void *const *args,size_t nargs,const uint32_t grid[3],
    const uint32_t block[3],size_t lds) {
  lie_qwen_f16_projection_plan p;
  if(arm>1 || stage>1 || !args || !lie_ssm_current_stage_plan(b,stamps,words,&p))
    return false;
  if(arm==1 && stage==0) {
    if(nargs!=13 || !lie_scm_arg(args[12],&stamps,sizeof stamps))return false;
    return lie_scm_graph_node_layout(b,arm,stage,args,12,grid,block,lds,true,false);
  }
  return lie_scm_graph_node_layout(b,arm,stage,args,nargs,grid,block,lds,true,false);
}
#endif
