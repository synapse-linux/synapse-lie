/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_SSM_Q8_TOKEN_BUFFER_PROBE_H
#define LIE_QUALIFICATION_SSM_Q8_TOKEN_BUFFER_PROBE_H
#include "ssm-probe-graph.h"
#include "ssm-q8-address.h"

/* The original checked256-lane offset remains unchanged. This private
 *512-lane ownership covers the same matrix with one Q8 block per lane. */
static inline bool lie_ssm_q8_token_buffer_offset(uint32_t row_block,
    uint32_t thread,uint32_t k_block,uint32_t *out) {
  if (!out || row_block>LIE_SSM_Q8_ROWS-256 || row_block%256 || thread>=512 ||
      k_block>=LIE_SSM_Q8_K32 || k_block%2) return false;
  const uint32_t offset=lie_ssm_q8_native_stage_offset(
      lie_ssm_q8_native_row_offset(row_block,thread,0),k_block,thread);
  if (offset>LIE_SSM_Q8_BYTES-LIE_SSM_Q8_BLOCK_BYTES) return false;
  *out=offset;
  return true;
}

/* Borrowed spans, actual native shape,history and convolution are accepted
 * identically for both arms. Only projection token ownership changes. */
static inline bool lie_qualify_ssm_q8_token_buffer_plan(
    bool candidate,const void *w,const void *x,const void *cw,const void *h,
    const void *q,const void *c,uint32_t n,uint32_t m,uint32_t k,
    uint32_t channels,uint32_t taps,lie_qwen_f16_projection_plan *out) {
  const lie_scm_binding b={w,x,cw,h,q,c,n};
  lie_qwen_f16_projection_plan p;
  if (!out || !lie_ssm_q8_source_span(w,LIE_SSM_Q8_BYTES) || !lie_scm_valid(&b) ||
      !lie_qualify_ssm_binding_plan(w,x,cw,h,q,c,n,m,k,channels,taps,&p))
    return false;
  if (candidate) { p.grid_x=n/256+(n%256!=0);p.threads=512; }
  *out=p;
  return true;
}

/* First validate the actual distinct candidate launch. Only then normalize
 * its geometry for the unchanged full-frame pointer/span/argument checker. */
static inline bool lie_ssm_q8_token_buffer_graph_node(const lie_scm_binding *b,
    unsigned arm,unsigned stage,const void *const *args,size_t nargs,
    const uint32_t grid[3],const uint32_t block[3],size_t lds) {
  if (!b || !grid || !block || arm>1 || stage>1) return false;
  if (arm==1 && stage==0) {
    if (grid[0]!=(b->rows+255u)/256u || grid[1]!=64 || grid[2]!=1 ||
        block[0]!=512 || block[1]!=1 || block[2]!=1) return false;
    const uint32_t native_grid[3]={(b->rows+127u)/128u,64,1};
    const uint32_t native_block[3]={256,1,1};
    return lie_scm_graph_node_layout(b,arm,stage,args,nargs,
                                     native_grid,native_block,lds,true,false);
  }
  return lie_scm_graph_node_layout(b,arm,stage,args,nargs,grid,block,lds,true,false);
}
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_SSM_TOKEN_BUFFER_DECLARE(name) \
bool name(const void *,const void *,const float *,const float *,float *,float *, \
    uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,void *)
LIE_SSM_TOKEN_BUFFER_DECLARE(lie_qualify_ssm_q8_token_buffer_parent);
LIE_SSM_TOKEN_BUFFER_DECLARE(lie_qualify_ssm_q8_token_buffer_candidate);
#undef LIE_SSM_TOKEN_BUFFER_DECLARE
#ifdef __cplusplus
}
#endif
#endif
