/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_HC_MIX_PARALLEL_H
#define LIE_QUALIFICATION_HC_MIX_PARALLEL_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
enum {LIE_HMP_UP,LIE_HMP_LOW,LIE_HMP_NORM,LIE_HMP_SCALES,LIE_HMP_GAMMA,
      LIE_HMP_MIX,LIE_HMP_HALF,LIE_HMP_Q8,LIE_HMP_COUNT};
typedef struct {void* data; size_t bytes;} lie_hmp_span;
typedef struct {
  uint32_t rows;
  bool deferred, q8;
  lie_hmp_span span[LIE_HMP_COUNT];
} lie_hmp_binding;
static inline bool lie_hmp_valid(const lie_hmp_binding* b) {
  if (!b || b->rows<16 || b->rows>8192) return false;
  const size_t n=b->rows;
  const size_t need[LIE_HMP_COUNT]={10240*320*2,n*320*2,n*10240*4,
      b->deferred?n*4*4:0,b->deferred?10240u*4u:0u,n*2560*4,n*2560*2,
      b->q8?((n+15)/16)*80*576:0};
  for (unsigned i=0;i<LIE_HMP_COUNT;++i) {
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
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_hc_mix_parallel(const lie_hmp_binding* b,bool candidate,
    void* stream_handle);
/* Host stub identity for captured-node verification; no GPU work enqueued. */
void* lie_qualify_hc_mix_function(bool candidate,bool deferred);
#ifdef __cplusplus
}
#endif
#endif
