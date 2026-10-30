/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_SSM_PROBE_GRAPH_H
#define LIE_QUALIFY_SSM_PROBE_GRAPH_H
#include "ssm-probe-binding.h"
#include <string.h>

/* Private qualification contract for HIP-owned host argument values only.
 * Device addresses are compared/range-checked, never dereferenced on the CPU. */
typedef struct {
  const void *weights, *input, *conv, *history, *qkv, *convolved;
  uint32_t rows;
} lie_scm_binding;

static inline bool lie_scm_valid(const lie_scm_binding *b) {
  lie_qwen_f16_projection_plan p;
  if (!b || sizeof(void *) != 8 || sizeof(size_t) != 8 ||
      !lie_qualify_ssm_binding_plan(b->weights,b->input,b->conv,b->history,
          b->qkv,b->convolved,b->rows,16384,2560,10240,4,&p)) return false;
  const void *ptrs[] = {b->weights,b->input,b->conv,b->history,b->qkv,b->convolved};
  const size_t bytes[] = {16384u * 80u * 34u,(size_t)b->rows * 2560u * 2u,
      10240u * 4u * 4u,10240u * 3u * 4u,
      (size_t)b->rows * 16384u * 4u,(size_t)b->rows * 10240u * 4u};
  for (unsigned i=0;i<6;i++) {
    const uintptr_t a=(uintptr_t)ptrs[i];
    if (bytes[i]>UINTPTR_MAX-a) return false;
    for (unsigned j=0;j<i;j++) {
      const uintptr_t z=(uintptr_t)ptrs[j];
      if (a<z+bytes[j] && z<a+bytes[i]) return false;
    }
  }
  return true;
}

static inline bool lie_scm_arg(const void *actual,const void *expected,size_t n) {
  return actual && memcmp(actual,expected,n)==0;
}

/* stage0 = projection, stage1 = convolution boundary. Function names and
 * frozen metadata identify the 12/8/7-argument ABI before this checker runs. */
static inline bool lie_scm_graph_node_layout(const lie_scm_binding *b,unsigned arm,
    unsigned stage,const void *const *args,size_t nargs,
    const uint32_t grid[3],const uint32_t block[3],size_t dynamic_lds,
    bool full_signature,bool small_tile) {
  if (!lie_scm_valid(b) || arm>1 || stage>1 || !args || !grid || !block ||
      nargs!=(stage ? 7u : full_signature ? 12u : 8u) || dynamic_lds ||
      block[0]!=256 || block[1]!=1 || block[2]!=1) return false;
  const size_t batch=b->rows,m=16384,k=2560;
  const uint32_t rows=b->rows,channels=10240,stride=16384;
  const void *null_pointer=NULL;
  const unsigned char empty_attention[72]={0};
#define LIE_SCM_P(i,field) lie_scm_arg(args[i],&b->field,sizeof(void *))
#define LIE_SCM_V(i,value) lie_scm_arg(args[i],&(value),sizeof(value))
  bool valid;
  if (stage) {
    valid=grid[0]==40 && grid[1]==(b->rows+31u)/32u && grid[2]==3 &&
        LIE_SCM_P(0,qkv) && LIE_SCM_P(1,conv) && LIE_SCM_P(2,history) &&
        LIE_SCM_P(3,convolved) && LIE_SCM_V(4,rows) &&
        LIE_SCM_V(5,channels) && LIE_SCM_V(6,stride);
  } else {
    const uint32_t tokens=small_tile?64u:128u;
    valid=grid[0]==(b->rows+tokens-1u)/tokens &&
        grid[1]==(small_tile?128u:64u) && grid[2]==1 &&
        LIE_SCM_P(0,weights) && LIE_SCM_P(1,input) && LIE_SCM_P(2,qkv) &&
        LIE_SCM_V(3,batch) && LIE_SCM_V(4,m) && LIE_SCM_V(5,k);
    if (!full_signature) valid=valid && LIE_SCM_P(6,conv) && LIE_SCM_P(7,convolved);
    else valid=valid && LIE_SCM_V(6,null_pointer) &&
        LIE_SCM_V(7,null_pointer) && LIE_SCM_V(8,null_pointer) &&
        LIE_SCM_P(9,conv) && LIE_SCM_P(10,convolved) &&
        lie_scm_arg(args[11],empty_attention,sizeof empty_attention);
  }
#undef LIE_SCM_V
#undef LIE_SCM_P
  return valid;
}

/* Candidate keeps BN128 but halves BM: verify its actual128feature grid,
 * then reuse the complete native argument parser with normalized row geometry.
 * This never mutates the actual captured node or the logged grid. */
static inline bool lie_ssm_q8_tile128_graph_node(const lie_scm_binding *b,
    unsigned arm,unsigned stage,const void *const *args,size_t nargs,
    const uint32_t grid[3],const uint32_t block[3],size_t dynamic_lds) {
  if (!grid) return false;
  uint32_t normalized[3]={grid[0],grid[1],grid[2]};
  if (stage==0 && arm==1) {
    if (grid[1]!=128) return false;
    normalized[1]=64;
  }
  return lie_scm_graph_node_layout(b,arm,stage,args,nargs,normalized,block,
                                  dynamic_lds,true,false);
}

/* Retained original mixed12/8 argument contract. */
static inline bool lie_scm_graph_node(const lie_scm_binding *b,unsigned arm,
    unsigned stage,const void *const *args,size_t nargs,
    const uint32_t grid[3],const uint32_t block[3],size_t dynamic_lds) {
  return lie_scm_graph_node_layout(b,arm,stage,args,nargs,grid,block,dynamic_lds,
                                  arm==0,false);
}

/* New private comparisons use the original full12-argument signature in
 * both arms. Modes1/2 compare native with BK2/BK4; mode3 compares BK2/BK4. */
static inline bool lie_ssm_small_graph_node(unsigned comparison,
    const lie_scm_binding *b,unsigned arm,unsigned stage,
    const void *const *args,size_t nargs,const uint32_t grid[3],
    const uint32_t block[3],size_t dynamic_lds) {
  if (comparison<1 || comparison>3) return false;
  return lie_scm_graph_node_layout(b,arm,stage,args,nargs,grid,block,dynamic_lds,
                                  true,arm!=0 || comparison==3);
}

/* Native output geometry/full ABI in all four register-scale comparisons. */
static inline bool lie_ssm_scale_register_graph_node(unsigned comparison,
    const lie_scm_binding *b,unsigned arm,unsigned stage,
    const void *const *args,size_t nargs,const uint32_t grid[3],
    const uint32_t block[3],size_t dynamic_lds) {
  if (comparison<1 || comparison>4) return false;
  return lie_scm_graph_node_layout(b,arm,stage,args,nargs,grid,block,dynamic_lds,
                                  true,false);
}

/* Both arms use the full native signature. Only complete2048-token chunks
 * may enter this private qualification graph; ragged callers stay native. */
static inline bool lie_ssm_full_tokens_graph_node(const lie_scm_binding *b,
    unsigned arm,unsigned stage,const void *const *args,size_t nargs,
    const uint32_t grid[3],const uint32_t block[3],size_t dynamic_lds) {
  if (!b || b->rows!=2048) return false;
  return lie_scm_graph_node_layout(b,arm,stage,args,nargs,grid,block,dynamic_lds,
                                  true,false);
}

/* Both the two-arm diagnostic and three-bank timing graphs use one stream. */
static inline bool lie_scm_graph_chain(const unsigned (*edges)[2],size_t n,
                                      unsigned nodes) {
  if (!edges || (nodes!=4 && nodes!=6) || n!=nodes-1) return false;
  unsigned seen=0;
  for (size_t i=0;i<n;i++) {
    const unsigned a=edges[i][0],z=edges[i][1];
    if (a>=nodes-1 || z!=a+1 || (seen&(1u<<a))) return false;
    seen|=1u<<a;
  }
  return seen==(1u<<(nodes-1))-1u;
}
static inline bool lie_scm_graph_edges(const unsigned (*edges)[2],size_t n) {
  return lie_scm_graph_chain(edges,n,4);
}
#endif
