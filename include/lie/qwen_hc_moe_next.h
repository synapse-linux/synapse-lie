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

static inline bool lie_qwen_hc_moe_next_spans(
    const lie_qwen_hc_moe_next_binding *b,
    const lie_qwen_hc_moe_next_buffer *prior) {
  if (!b || b->rows < 16 || b->rows > 8192 || b->hidden != 2560 ||
      b->streams != 4 || !b->used || b->used > 32 || b->parts != 3 ||
      b->gate_stride < 1 || b->gate_stride > 4096) return false;
  const size_t n = b->rows, d = 10240, h = 2560;
  const size_t need[] = {n*d*4, n*b->used*h*2,
    n*b->used*4, n*h*4, ((n-1)*b->gate_stride+1)*4, n*12*4, d*4,
    n*4*4, n*d*2, 4*d*4, n*12*4, n*h*4, n*4*4};
  const size_t align[] = {16,16,4,16,4,4,16,16,4,16,4,16,16};
  const size_t count = LIE_QWEN_HMN_BUFFERS + (prior ? 2 : 0);
  uintptr_t address[LIE_QWEN_HMN_BUFFERS + 2];
  for (size_t i = 0; i < count; ++i) {
    const lie_qwen_hc_moe_next_buffer *span = i < LIE_QWEN_HMN_BUFFERS
        ? &b->buffer[i] : &prior[i - LIE_QWEN_HMN_BUFFERS];
    const uintptr_t at = (uintptr_t)span->data;
    if (!at || at % align[i] || span->bytes < need[i] ||
        at > UINTPTR_MAX - need[i]) return false;
    address[i] = at;
    for (size_t j = 0; j < i; ++j) {
      const uintptr_t other = address[j];
      if (i == LIE_QWEN_HMN_NEXT && j == LIE_QWEN_HMN_INJECT && at == other) continue;
      if (!(at + need[i] <= other || other + need[j] <= at)) return false;
    }
  }
  return true;
}

static inline bool lie_qwen_hc_moe_next_plan(const lie_qwen_hc_moe_next_binding *b) {
  return lie_qwen_hc_moe_next_spans(b, NULL);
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
/* The preceding attention row and inject weights are read only at retirement.
 * Neither may alias a scratch loan written by the ordinary HC continuation. */
static inline bool lie_qwen_hc_moe_half_resume_plan(
    const lie_qwen_hc_moe_next_binding *b,
    lie_qwen_hc_moe_next_buffer prior_row,
    lie_qwen_hc_moe_next_buffer prior_weights) {
  const lie_qwen_hc_moe_next_buffer prior[] = {prior_row, prior_weights};
  return lie_qwen_hc_moe_register_even_shape(b) &&
      lie_qwen_hc_moe_next_spans(b, prior);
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
 * The caller separately supplies ordinary-prefill and steering eligibility.
 * Context eligibility never substitutes for the borrowed-span validation. */
static inline bool lie_qwen_hc_moe_register_even_context_allowed(
    uint32_t prefix, uint32_t rows, uint32_t capacity) {
  const lie_kernel_context_scope scope = {2048, 262144};
  return rows == 2048 && lie_kernel_context_allowed(&scope, prefix, rows, capacity);
}
/* Original Q2 AR C1 ABBA qualifies full chunks through the 256K frontier. */
static inline bool lie_qwen_hc_moe_half_resume_default(
    uint32_t prefix, uint32_t rows, uint32_t capacity) {
  const lie_kernel_context_scope scope = {2048, 262144};
  return rows == 2048 && prefix % 2048 == 0 &&
      lie_kernel_context_allowed(&scope, prefix, rows, capacity);
}
/* C1 lazy MTP. The cold 2K comparison, full state and HTTP tasks cover
 * only this allocation. Restored chunks have separate qualification. */
static inline bool lie_qwen_q2_mtp_short_hc(
    bool selected, uint32_t prefix, uint32_t rows, uint32_t capacity) {
  return selected && prefix == 0 && rows == 2048 && capacity == 4096;
}
/* Original Q2 C1 lazy MTP with release allocation and a restored first chunk. */
static inline bool lie_qwen_hc_moe_half_resume_mtp_default(
    uint32_t prefix, uint32_t rows, uint32_t capacity) {
  return prefix == 2048 && rows == 2048 && capacity == 262273;
}
/* Qualified third and fourth chunks for original Q2 C1 lazy MTP. */
static inline bool lie_qwen_q2_mtp_later_full_chunk(
    uint32_t prefix, uint32_t rows, uint32_t capacity) {
  return (prefix == 4096 || prefix == 6144) && rows == 2048 && capacity == 262273;
}
/* Only the next two complete release-walk intervals. These controls
 * never admit a partial chunk, another allocation or a decode row. */
#define LIE_QWEN_Q2_PANEL_12K_ENV "LIE_DIAG_QWEN_Q2_MTP_12K_PANEL16"
#define LIE_QWEN_Q2_HC_12K_ENV "LIE_DIAG_QWEN_Q2_MTP_12K_HC"
static inline bool lie_qwen_q2_mtp_12k_default(
    uint32_t width, uint32_t capacity, uint32_t chunk, bool vision) {
  return width == 1 && capacity == 262273 && chunk == 2048 && !vision;
}
/* Only the release profile may opt into the cold 2K residual.
 * The native 4096 allocation keeps its own qualification above. */
#define LIE_QWEN_Q2_FIRST_ENV "LIE_DIAG_QWEN_Q2_MTP_FIRST_HC"
static inline bool lie_qwen_q2_mtp_first_enabled(
    bool release_profile, bool short_hc, const char *enable_first) {
  return release_profile && short_hc && lie_kernel_variant_enabled(false, enable_first);
}
static inline bool lie_qwen_q2_mtp_release_first(
    bool enabled, uint32_t prefix, uint32_t rows, uint32_t capacity) {
  return enabled && prefix == 0 && rows == 2048 && capacity == 262273;
}
static inline bool lie_qwen_q2_mtp_extended_chunk(
    uint32_t prefix, uint32_t rows, uint32_t capacity) {
  return (prefix == 8192 || prefix == 10240) && rows == 2048 && capacity == 262273;
}
/* The same limit selects the provider path and its SSD marker. Existing
 * 12K overrides keep their original scope outside the release profile. */
#define LIE_QWEN_Q2_32K_ENV "LIE_DIAG_QWEN_Q2_MTP_32K"
static inline uint32_t lie_qwen_q2_mtp_limit(
    bool release_profile, const char *enable_12k, const char *enable_32k) {
  if (!lie_kernel_variant_enabled(release_profile, enable_12k)) return 0;
  return release_profile && lie_kernel_variant_enabled(false, enable_32k) ? 32768 : 12288;
}
static inline bool lie_qwen_q2_mtp_continuation(
    uint32_t limit, uint32_t prefix, uint32_t rows, uint32_t capacity) {
  if (limit == 12288) return lie_qwen_q2_mtp_extended_chunk(prefix, rows, capacity);
  return limit == 32768 && capacity == 262273 && rows == 2048 &&
      prefix >= 8192 && prefix < limit && prefix % 2048 == 0;
}
/* Use the same allocation gate at provider construction and in SSD identity.
 * The gfx1151 Q2 route still checks the actual target call and tensor types. */
static inline bool lie_qwen_q2_mtp_c8_default(
    uint32_t width, uint32_t capacity, uint32_t chunk, bool vision) {
  return width == 8 && capacity == 16384 && chunk == 2048 && !vision;
}
/* Four qualified text chunks. Verification, correction and decode never
 * supply shared_target. Diagnostic overrides cannot widen these bounds. */
static inline bool lie_qwen_q2_mtp_c8_prompt(
    bool selected, bool shared_target, uint32_t prefix, uint32_t rows, uint32_t capacity) {
  return selected && shared_target && capacity == 16384 && rows == 2048 &&
      prefix <= 6144 && prefix % 2048 == 0;
}
#endif
