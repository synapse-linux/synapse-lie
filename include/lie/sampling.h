/* SPDX-License-Identifier: MIT */
/* Model-neutral, caller-owned dense sampling. No device or protocol dependency. */
#ifndef LIE_SAMPLING_H
#define LIE_SAMPLING_H
#include "lie/dry.h"
#include "lie/executor.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_SAMPLING_ABI 2u
typedef enum {
  LIE_SAMPLING_OK, LIE_SAMPLING_INVALID, LIE_SAMPLING_NO_FINITE,
  LIE_SAMPLING_RESOURCE, LIE_SAMPLING_NONFINITE
} lie_sampling_status;
/* Preserve the provider's C++ default initialization without changing C layout. */
#ifdef __cplusplus
#define LIE_SAMPLING_ZERO = 0
#else
#define LIE_SAMPLING_ZERO
#endif
typedef struct lie_sampling_penalty {
  uint32_t token LIE_SAMPLING_ZERO;
  uint32_t generated_count LIE_SAMPLING_ZERO;
  uint32_t repeated LIE_SAMPLING_ZERO;
} lie_sampling_penalty;
typedef struct lie_sampling_probability {
  uint32_t token LIE_SAMPLING_ZERO;
  double value LIE_SAMPLING_ZERO;
} lie_sampling_probability;
#undef LIE_SAMPLING_ZERO
typedef struct {
  uint32_t abi_version, struct_bytes;
  float temperature;
  int32_t top_k;
  float top_p, min_p;
  size_t min_keep;
  float repeat_penalty, frequency_penalty, presence_penalty;
} lie_sampling_options;
/* Seeded model-generation sampling config retained by the GPU, nucleus and
 * generation APIs. Dense caller-owned sampling uses lie_sampling_options. */
typedef struct {
  uint64_t seed;
  double temperature, top_p;
  uint32_t top_k;
} lie_sampling;
/* Scalar request controls for the selected model sampler. Constraint, DRY and
 * bias storage remain separate immutable request loans. Existing dense-row
 * options keep their ABI and projection unchanged. */
typedef struct {
  float temperature;
  int32_t top_k;
  float top_p, min_p;
  size_t min_keep;
  int64_t seed;
  float repeat_penalty;
  size_t repeat_last_n;
  float frequency_penalty, presence_penalty;
} lie_sampling_policy;
typedef enum {
  LIE_SAMPLING_POLICY_OK,
  LIE_SAMPLING_POLICY_TEMPERATURE,
  LIE_SAMPLING_POLICY_TOP_K,
  LIE_SAMPLING_POLICY_TOP_P,
  LIE_SAMPLING_POLICY_MIN_P,
  LIE_SAMPLING_POLICY_SEED,
  LIE_SAMPLING_POLICY_REPEAT,
  LIE_SAMPLING_POLICY_FREQUENCY,
  LIE_SAMPLING_POLICY_PRESENCE
} lie_sampling_policy_status;
void lie_sampling_policy_init(lie_sampling_policy *);
lie_sampling_policy_status lie_sampling_policy_validate(const lie_sampling_policy *);
bool lie_sampling_policy_penalties_enabled(const lie_sampling_policy *,
                                           bool has_dry, bool has_bias);
bool lie_sampling_policy_uses_random(const lie_sampling_policy *);
/* GPU verification supports ordinary repeat/frequency/presence penalties.
 * Grammar, DRY and logit bias keep their existing host-policy fallback. */
bool lie_sampling_policy_verification_argmax(const lie_sampling_policy *,
    bool has_constraint, bool has_dry, bool has_bias);
bool lie_sampling_policy_unmodified_argmax(const lie_sampling_policy *,
                                            bool has_constraint,
                                            bool has_dry, bool has_bias);
/* Request-owned draw state. A deferred residual token is consumed only after
 * vocabulary and grammar checks; failed checks leave it pending. Numerical
 * distribution helpers may borrow &rng, but may not retain that pointer. */
typedef struct {
  uint64_t rng;
  uint32_t pending;
  bool has_pending;
} lie_sampling_draw_state;
void lie_sampling_draw_init(lie_sampling_draw_state *, uint64_t);
void lie_sampling_draw_copy(lie_sampling_draw_state *,
                            const lie_sampling_draw_state *);
void lie_sampling_draw_set_rng(lie_sampling_draw_state *, uint64_t);
void lie_sampling_draw_clear_pending(lie_sampling_draw_state *);
bool lie_sampling_draw_defer(lie_sampling_draw_state *, uint32_t);
bool lie_sampling_draw_peek(const lie_sampling_draw_state *, uint32_t *);
/* Compatibility owner for original CUDA-client host comparison and fallback
 * sampling. This preserves TensorFold's keyed full-row contract; new core
 * clients should use the dense row API below or their selected device sampler. */
typedef struct lie_sampler lie_sampler;
lie_status lie_sampler_plan(uint32_t vocabulary, const lie_sampling *, size_t *,
                            lie_error *);
lie_status lie_sampler_create(uint32_t vocabulary, const lie_sampling *,
                              size_t memory_budget_bytes, lie_sampler **,
                              lie_error *);
lie_status lie_sampler_bf16(lie_sampler *, const uint16_t *, size_t,
                            uint64_t position, int32_t *, lie_error *);
lie_status lie_sampler_f32(lie_sampler *, const float *, size_t,
                           uint64_t position, int32_t *, lie_error *);
void lie_sampler_destroy(lie_sampler **);
typedef struct {
  const float *logits;
  size_t count;
  /* Strictly ascending token IDs; generated counts do not include the prompt. */
  const lie_sampling_penalty *penalties;
  size_t penalty_count;
  const float *bias;
  size_t bias_count;
  /* Optional already-compiled grammar mask: zero forbids that vocabulary ID. */
  const uint8_t *allowed;
  size_t allowed_count;
  lie_dry_state *dry; /* Optional sequence-owned state, prepared by the sampler. */
} lie_sampling_row;
/* Growth preserves existing entries and returns live, suitably aligned storage.
 * The callback must not throw or retain a pointer borrowed from a row. Clients
 * enforce their own allocation budget; the library never allocates or frees. */
typedef int (*lie_sampling_grow)(void *, size_t, lie_sampling_probability **,
                                size_t *);
typedef struct {
  lie_sampling_probability *entries;
  size_t capacity;
  lie_sampling_grow grow;
  void *context;
} lie_sampling_workspace;
void lie_sampling_options_init(lie_sampling_options *);
lie_sampling_status lie_sampling_options_validate(const lie_sampling_options *);
double lie_sampling_penalize(double, float repeat, float frequency,
                            float presence, uint32_t repeated,
                            uint32_t generated_count);
lie_sampling_status lie_sampling_greedy(const lie_sampling_row *,
                                       const lie_sampling_options *, uint32_t *);
/* Order: penalties/bias, temperature, top-k, top-p, min-p. Equal ranked logits
 * retain ascending token IDs; the unfiltered linear path retains vocabulary
 * order. Returned probabilities sum to one within floating-point rounding.
 * Failure publishes count zero; workspace contents may have changed. */
lie_sampling_status lie_sampling_build(const lie_sampling_row *,
                                      const lie_sampling_options *,
                                      lie_sampling_workspace *, size_t *count);
/* Explicit request-owned xorshift64* state. Zero receives a fixed nonzero state.
 * Singleton distributions consume no draw. Invalid input never advances RNG. */
uint64_t lie_sampling_next_random(uint64_t *);
double lie_sampling_uniform(uint64_t *);
/* Stateless TensorFold sampling key for replicated rows: identical
 * (seed, position, token) inputs always produce the original uniform draw. */
double lie_sampling_uniform_keyed(uint64_t seed,uint64_t position,uint32_t token);
lie_sampling_status lie_sampling_draw(const lie_sampling_probability *, size_t,
                                     uint64_t *, uint32_t *);
#ifdef __cplusplus
}
#endif
#endif
