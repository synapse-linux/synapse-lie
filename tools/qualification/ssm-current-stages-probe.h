/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_SSM_CURRENT_STAGES_PROBE_H
#define LIE_QUALIFICATION_SSM_CURRENT_STAGES_PROBE_H
#include "ssm-probe-graph.h"
#include "ssm-q8-address.h"
#define LIE_SSM_CURRENT_STAGE_MARKS 4u
#define LIE_SSM_CURRENT_STAGE_WORDS (17u*64u*8u*LIE_SSM_CURRENT_STAGE_MARKS)

/* Private borrowed diagnostic span,not a model/engine/public interface. */
static inline bool lie_ssm_current_stage_plan(const lie_scm_binding *b,
    const uint64_t *stamps,size_t words,lie_qwen_f16_projection_plan *out) {
  if (!b || !out || !stamps || !lie_scm_valid(b) || b->rows>2049 ||
      !lie_ssm_q8_source_span(b->weights,LIE_SSM_Q8_BYTES) ||
      (uintptr_t)stamps%8 || words>LIE_SSM_CURRENT_STAGE_WORDS ||
      words<(size_t)((b->rows+127u)/128u)*64u*8u*LIE_SSM_CURRENT_STAGE_MARKS)
    return false;
  const uintptr_t begin=(uintptr_t)stamps;
  const size_t bytes=words*sizeof(uint64_t);
  if (begin>UINTPTR_MAX-bytes) return false;
  const void *ptrs[6]={b->weights,b->input,b->conv,b->history,b->qkv,b->convolved};
  const size_t sizes[6]={LIE_SSM_Q8_BYTES,(size_t)b->rows*2560u*2u,
    10240u*4u*4u,10240u*3u*4u,(size_t)b->rows*16384u*4u,
    (size_t)b->rows*10240u*4u};
  for(unsigned i=0;i<6;++i) {
    const uintptr_t other=(uintptr_t)ptrs[i];
    if(other>UINTPTR_MAX-sizes[i] || !(begin+bytes<=other || other+sizes[i]<=begin))
      return false;
  }
  return lie_qualify_ssm_binding_plan(b->weights,b->input,b->conv,b->history,
      b->qkv,b->convolved,b->rows,16384,2560,10240,4,out);
}
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_ssm_current_stages(const void *,const void *,const float *,
    const float *,float *,float *,uint32_t,uint32_t,uint32_t,uint32_t,uint32_t,
    void *,uint64_t *,size_t);
bool lie_qualify_ssm_current_clock(uint64_t *,size_t,uint32_t,void *);
#ifdef __cplusplus
}
#endif
#endif
