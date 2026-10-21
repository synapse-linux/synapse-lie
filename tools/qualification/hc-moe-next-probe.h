/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_HC_MOE_NEXT_H
#define LIE_QUALIFY_HC_MOE_NEXT_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

/* Private qualification envelope. No production selector or exported ABI. */
enum { LIE_HMN_RES, LIE_HMN_EXPERT, LIE_HMN_WEIGHTS, LIE_HMN_SHARED,
       LIE_HMN_GATE, LIE_HMN_INJECT, LIE_HMN_GAMMA, LIE_HMN_SCALES,
       LIE_HMN_HALF, LIE_HMN_NEXT_W, LIE_HMN_NEXT, LIE_HMN_BUFFERS };
typedef struct { void *data; size_t bytes; } lie_hmn_buffer;
typedef struct {
  uint32_t rows, hidden, streams, used, parts, gate_stride;
  lie_hmn_buffer buffer[LIE_HMN_BUFFERS];
} lie_hmn_binding;

static inline bool lie_hmn_plan(const lie_hmn_binding *b) {
  if (!b || b->rows < 16 || b->rows > 8192 || b->hidden != 2560 ||
      b->streams != 4 || !b->used || b->used > 32 || b->parts != 3 ||
      b->gate_stride < 1 || b->gate_stride > 4096) return false;
  const size_t n = b->rows, d = 10240, h = 2560;
  const size_t need[LIE_HMN_BUFFERS] = {n*d*4, n*b->used*h*2,
    n*b->used*4, n*h*4, n*b->gate_stride*4, n*12*4, d*4,
    n*4*4, n*d*2, 4*d*4, n*12*4};
  const size_t align[LIE_HMN_BUFFERS] = {16,16,4,16,4,4,16,16,4,16,4};
  for (size_t i = 0; i < LIE_HMN_BUFFERS; ++i) {
    const uintptr_t at = (uintptr_t)b->buffer[i].data;
    if (!at || at % align[i] || b->buffer[i].bytes < need[i] ||
        at > UINTPTR_MAX - need[i]) return false;
    for (size_t j = 0; j < i; ++j) {
      const uintptr_t other = (uintptr_t)b->buffer[j].data;
      if (i == LIE_HMN_NEXT && j == LIE_HMN_INJECT && at == other) continue;
      if (!(at + need[i] <= other || other + need[j] <= at)) return false;
    }
  }
  return true;
}
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_hc_moe_next(const lie_hmn_binding *, bool fused, void *stream);
#ifdef __cplusplus
}
#endif
#endif
