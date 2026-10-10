/* SPDX-License-Identifier: MIT */
#ifndef LIE_SAMPLING_H
#define LIE_SAMPLING_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_sampler lie_sampler;
typedef struct {
    uint64_t seed;
    double temperature,top_p; /* finite; temperature<=0 greedy, top_p in [0,1] */
    uint32_t top_k; /* 0=all; values above vocabulary are clamped */
} lie_sampling;
/* Requested heap bytes only; no allocation, model, device or payload access.
 * Vocab 1..INT32_MAX. Configuration is immutable after creation. */
lie_status lie_sampler_plan(uint32_t vocab,const lie_sampling *,size_t *,lie_error *);
lie_status lie_sampler_create(uint32_t vocab,const lie_sampling *,size_t budget,lie_sampler **,lie_error *);
/* Exclusive caller use (no thread affinity). Full vocabulary row, exact length.
 * Input and output must be disjoint. Finite logits and -infinity masks allowed;
 * NaN, +infinity and all-masked rows fail without changing the output token.
 * No allocation, RNG advancement, model state mutation or token publication.
 * FE_TONEAREST is required. Work storage is reused, including after failure. */
lie_status lie_sampler_bf16(lie_sampler *,const uint16_t *,size_t,uint64_t position,int32_t *,lie_error *);
lie_status lie_sampler_f32(lie_sampler *,const float *,size_t,uint64_t position,int32_t *,lie_error *);
/* Original choose_rows over a producer's complete candidate shortlist.
 * Physical IDs key draws and ties; count is 1..planned vocabulary, not the
 * physical vocabulary size. min_p follows original scaled-logit threshold.
 * The producer owns unique/nonnegative IDs. No allocation or model forward.
 * Inputs/output must be disjoint; refusal preserves the output token. */
lie_status lie_sampler_candidates_f32(lie_sampler *,const float *,const int32_t *,size_t,uint64_t,double min_p,int32_t *,lie_error *);
void lie_sampler_destroy(lie_sampler **);
/* Pure keyed draw primitive, including modulo-2^64 key arithmetic. The formula
 * follows TensorFold; its upper midpoint may round to exactly 1 in binary64. */
double lie_sampling_uniform(uint64_t seed,uint64_t position,uint32_t token);
/* SHA256 of comma-separated nonnegative decimal physical IDs + '|' + decimal
 * signed salt; low 8 digest bytes little-endian, masked to 63 bits. Streaming,
 * no prompt-sized allocation. Output unchanged on invalid inputs. */
lie_status lie_sampling_seed(const int32_t *,size_t count,int64_t salt,uint64_t *,lie_error *);
/* TensorFold's default prompt-derived seed, including its optional integer
 * TENSORFOLD_SEED_SALT environment value (unset/blank means zero). */
lie_status lie_sampling_seed_from_environment(const int32_t *,size_t count,uint64_t *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
