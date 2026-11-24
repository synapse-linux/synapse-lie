/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_HC_MOE_NEXT_H
#define LIE_QWEN_HC_MOE_NEXT_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include "lie/kernel_plan.h"

/* Borrowed device spans. Shape and alias validation precedes every enqueue.
 * The wider envelope is for numerical qualification; the model selector is
 * separately restricted to ordinary 2048-row prefill. */
enum { LIE_QWEN_HMN_RES, LIE_QWEN_HMN_EXPERT, LIE_QWEN_HMN_WEIGHTS, LIE_QWEN_HMN_SHARED,
       LIE_QWEN_HMN_GATE, LIE_QWEN_HMN_INJECT, LIE_QWEN_HMN_GAMMA, LIE_QWEN_HMN_SCALES,
       LIE_QWEN_HMN_HALF, LIE_QWEN_HMN_NEXT_W, LIE_QWEN_HMN_NEXT, LIE_QWEN_HMN_BUFFERS };
typedef struct { void *data; size_t bytes; } lie_qwen_hc_moe_next_buffer;
typedef struct {
  uint32_t rows, hidden, streams, used, parts, gate_stride;
  lie_qwen_hc_moe_next_buffer buffer[LIE_QWEN_HMN_BUFFERS];
} lie_qwen_hc_moe_next_binding;

static inline bool lie_qwen_hc_moe_next_plan(const lie_qwen_hc_moe_next_binding *b) {
  if (!b || b->rows < 16 || b->rows > 8192 || b->hidden != 2560 ||
      b->streams != 4 || !b->used || b->used > 32 || b->parts != 3 ||
      b->gate_stride < 1 || b->gate_stride > 4096) return false;
  const size_t n = b->rows, d = 10240, h = 2560;
  const size_t need[LIE_QWEN_HMN_BUFFERS] = {n*d*4, n*b->used*h*2,
    n*b->used*4, n*h*4, ((n-1)*b->gate_stride+1)*4, n*12*4, d*4,
    n*4*4, n*d*2, 4*d*4, n*12*4};
  const size_t align[LIE_QWEN_HMN_BUFFERS] = {16,16,4,16,4,4,16,16,4,16,4};
  for (size_t i = 0; i < LIE_QWEN_HMN_BUFFERS; ++i) {
    const uintptr_t at = (uintptr_t)b->buffer[i].data;
    if (!at || at % align[i] || b->buffer[i].bytes < need[i] ||
        at > UINTPTR_MAX - need[i]) return false;
    for (size_t j = 0; j < i; ++j) {
      const uintptr_t other = (uintptr_t)b->buffer[j].data;
      if (i == LIE_QWEN_HMN_NEXT && j == LIE_QWEN_HMN_INJECT && at == other) continue;
      if (!(at + need[i] <= other || other + need[j] <= at)) return false;
    }
  }
  return true;
}

/* The host model route must not reach this variant from decode, verification,
 * MTP, batch, PLE-modified residuals or a steering edit. */
static inline bool lie_qwen_hc_moe_next_rows(uint32_t rows, bool ordinary_prefill,
                                            bool adjacent, bool steering) {
  return rows == 2048 && ordinary_prefill && adjacent && !steering;
}
/* Exact R325/R332 model envelope. This shape predicate
 * is not a borrowed-span validator or GPU admission. The caller keeps the
 * existing ordinary-prefill/adjacent/no-steering/no-MTP phase contract, and
 * the numerical entry validates every span before enqueueing. */
static inline bool lie_qwen_hc_moe_register_even_shape(
    const lie_qwen_hc_moe_next_binding *b) {
  return b && b->rows == 2048 && b->hidden == 2560 && b->streams == 4 &&
         b->used == 10 && b->parts == 3 && b->gate_stride == 513;
}
/* Additive internal kernel choice. The existing model owner still supplies
 * phase/context/storage eligibility; enqueue independently checks all loans.
 * Qualification is a build/target capability, never inferred from a pointer. */
typedef enum {
  LIE_QWEN_HMN_VARIANT_REFUSED = 0,
  LIE_QWEN_HMN_VARIANT_REGISTER_EVEN,
  LIE_QWEN_HMN_VARIANT_ISSUE_FENCE,
  LIE_QWEN_HMN_VARIANT_BALANCED_PREPARE
} lie_qwen_hc_moe_register_even_variant;
#ifdef __cplusplus
extern "C" {
#endif
lie_qwen_hc_moe_register_even_variant lie_qwen_hc_moe_register_even_select(
    const lie_qwen_hc_moe_next_binding *binding, bool issue_fence_qualified);
/* The balanced producer inherits the selected issue-fence envelope. This
 * additive selector does not change existing enum values or phase/loan gates. */
lie_qwen_hc_moe_register_even_variant lie_qwen_hc_moe_balanced_select(
    const lie_qwen_hc_moe_next_binding *binding, bool balanced_qualified);
#ifdef __cplusplus
}
#endif
static inline bool lie_qwen_hc_moe_register_even_enabled(
    bool qualified_default, const char *override) {
  return lie_kernel_variant_enabled(qualified_default, override);
}
/* R332's complete 2K..256K physical-frontier envelope; not a fitted cutoff.
 * The caller separately supplies ordinary-prefill/no-MTP/no-steering semantics.
 * Context eligibility never substitutes for the borrowed-span validation. */
static inline bool lie_qwen_hc_moe_register_even_context_allowed(
    uint32_t prefix, uint32_t rows, uint32_t capacity) {
  const lie_kernel_context_scope scope = {2048, 262144};
  return rows == 2048 && lie_kernel_context_allowed(&scope, prefix, rows, capacity);
}
#endif
