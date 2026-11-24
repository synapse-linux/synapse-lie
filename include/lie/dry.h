/* SPDX-License-Identifier: MIT */
#ifndef LIE_DRY_H
#define LIE_DRY_H
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_DRY_ABI 1u
#define LIE_DRY_BREAKER_TAIL_MAX 20u
typedef struct {
  uint32_t abi_version, struct_bytes;
  float multiplier, base;
  uint32_t allowed_length, penalty_last_n;
} lie_dry_options;
/* A breaker begins with head and is followed by exactly tail_count IDs.
 * Empty tails also exempt the head token from a DRY penalty. */
typedef struct {
  uint32_t head, tail_count, tail[LIE_DRY_BREAKER_TAIL_MAX];
} lie_dry_breaker;
typedef struct lie_dry_state lie_dry_state;
typedef enum { LIE_DRY_OK, LIE_DRY_INVALID, LIE_DRY_RESOURCE } lie_dry_status;
void lie_dry_options_init(lie_dry_options *);
int lie_dry_options_valid(const lie_dry_options *);
int lie_dry_enabled(const lie_dry_options *);
/* Owns a bounded history and a copy of the supplied, tokenized breakers.
 * max_bytes includes the object, arrays and breaker records. Disabled options
 * create a NULL state: no history allocation or per-token work. */
lie_dry_status lie_dry_create(const lie_dry_options *, uint32_t vocab,
                              const lie_dry_breaker *, size_t breaker_count,
                              size_t max_bytes, lie_dry_state **);
lie_dry_status lie_dry_clone(const lie_dry_state *, lie_dry_state **);
void lie_dry_destroy(lie_dry_state *);
size_t lie_dry_bytes(const lie_dry_state *);
uint32_t lie_dry_vocabulary(const lie_dry_state *);
typedef struct {
  const uint32_t *spans[2];
  size_t counts[2];
} lie_dry_history_view;
/* Chronological effective DRY window, split only at the owned ring boundary.
 * Borrowed until the next accept/reset/destroy. No allocation, preparation,
 * dirty/RNG/policy change; a NULL/empty state returns two empty spans. */
lie_dry_history_view lie_dry_history(const lie_dry_state *);
/* Tokenizer callbacks expose decoded bytes and tokenize without BOS/EOS or
 * special-token interpretation. tail returns at most capacity IDs, truncating
 * a longer encoding to capacity. Borrowed piece bytes survive until next call.
 * Breaker compilation follows overlapping token pieces, not just Encode(str).
 * Requested record capacity is bounded by max_bytes; allocator metadata,
 * transient realloc copies and tokenizer scratch are outside that bound.
 * Returned records are caller-owned. */
typedef int (*lie_dry_piece_fn)(void *, uint32_t, const char **, size_t *);
typedef int (*lie_dry_tail_fn)(void *, const char *, size_t, uint32_t *, size_t, size_t *);
lie_dry_status lie_dry_compile_breakers(uint32_t vocab,
    const char *const *strings, size_t count, lie_dry_piece_fn, lie_dry_tail_fn,
    void *context, size_t max_bytes, lie_dry_breaker **records, size_t *record_count);
void lie_dry_breakers_free(lie_dry_breaker *);
/* Prompt reset and committed-token acceptance are independent of KV/RNG.
 * Invalid IDs are rejected before history changes; no allocation occurs.
 * A speculative clone owns independent history. */
lie_dry_status lie_dry_reset(lie_dry_state *, const uint32_t *, size_t);
lie_dry_status lie_dry_accept(lie_dry_state *, const uint32_t *, size_t);
/* Prepare at most once per committed-history change, then read adjusted logits.
 * One sequence owner calls these functions; no threads or device calls. */
void lie_dry_prepare(lie_dry_state *);
float lie_dry_adjust(const lie_dry_state *, uint32_t token, float logit);
#ifdef __cplusplus
}
#endif
#endif
