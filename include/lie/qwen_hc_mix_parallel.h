/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_HC_MIX_PARALLEL_H
#define LIE_QWEN_HC_MIX_PARALLEL_H
#include "lie/qwen_hc.h"
/* Borrowed GPU spans; validate all used ranges before enqueue. No ownership
 * transfer, allocation, synchronization or format conversion. */
enum {LIE_QWEN_HMP_UP,LIE_QWEN_HMP_LOW,LIE_QWEN_HMP_NORM,LIE_QWEN_HMP_SCALES,LIE_QWEN_HMP_GAMMA,
      LIE_QWEN_HMP_MIX,LIE_QWEN_HMP_HALF,LIE_QWEN_HMP_Q8,LIE_QWEN_HMP_COUNT};
typedef struct {void* data; size_t bytes;} lie_qwen_hmp_span;
typedef struct {
  uint32_t rows;
  bool deferred, q8;
  lie_qwen_hmp_span span[LIE_QWEN_HMP_COUNT];
} lie_qwen_hmp_binding;
static inline bool lie_qwen_hmp_valid(const lie_qwen_hmp_binding* b) {
  if (!b || b->rows<16 || b->rows>8192) return false;
  const size_t n=b->rows;
  const size_t need[LIE_QWEN_HMP_COUNT]={10240*320*2,n*320*2,n*10240*4,
      b->deferred?n*4*4:0,b->deferred?10240u*4u:0u,n*2560*4,n*2560*2,
      b->q8?((n+15)/16)*80*576:0};
  for (unsigned i=0;i<LIE_QWEN_HMP_COUNT;++i) {
    if (!need[i]) continue;
    uintptr_t p=(uintptr_t)b->span[i].data;
    if (!p || p%16 || b->span[i].bytes<need[i] ||
        p>UINTPTR_MAX-need[i]) return false;
    for (unsigned j=0;j<i;++j) {
      if (!need[j]) continue;
      uintptr_t q=(uintptr_t)b->span[j].data;
      if (p<q+need[j] && q<p+need[i]) return false;
    }
  }
  return true;
}
/* Model selection is separate from the wider synthetic binding envelope.
 * Injection partials must already be supplied by the adjacent producer. */
static inline bool lie_qwen_hmp_eligible(const lie_qwen_hc_projection_request* p,
    bool ordinary_prefill,bool deferred,bool q8,bool inject_ready) {
  if (!p || !ordinary_prefill || !inject_ready || p->rows!=2048 ||
      p->max_batch<p->rows || p->max_half_cols<10240 || p->hidden!=2560 ||
      p->streams!=4 || p->rank!=320 || p->hc_dim!=10240 || p->xn_half ||
      !p->matrix_rows || p->exact_verify_pair || !p->has_inject || !p->inject_output ||
      p->down.storage_type!=1 || p->down.rows!=320 || p->down.cols!=10240 ||
      p->up.storage_type!=1 || p->up.rows!=10240 || p->up.cols!=320 ||
      p->inject.storage_type!=0 || p->inject.rows!=4 || p->inject.cols!=10240)
    return false;
  return deferred != q8;
}
#endif
