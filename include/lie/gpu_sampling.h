/* SPDX-License-Identifier: MIT */
#ifndef LIE_GPU_SAMPLING_H
#define LIE_GPU_SAMPLING_H
#include "lie/gpu_launch.h"
#include "lie/sampling.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_GPU_INVALID_SAMPLE_TOKEN UINT32_MAX
typedef struct {
    float temperature;
    int32_t top_k;
    float top_p, min_p;
    size_t min_keep;
    float repeat_penalty, frequency_penalty, presence_penalty;
    double uniform;
} lie_gpu_sampling_parameters;
/* Borrowed device workspace. No allocator, upstream, stream or model types.
 * All spans/queue consumers must retire before the owner reuses/releases them. */
typedef struct {
    float *adjusted_logits, *sorted_logits;
    uint32_t *token_ids, *sorted_token_ids;
    lie_sampling_penalty *penalties;
    uint32_t *draft_candidate_ids;
    float *draft_candidate_probabilities;
    uint32_t *speculative_accepted;
    void *sort_temp_storage;
    size_t sort_temp_storage_bytes, vocab_size, penalty_capacity;
} lie_gpu_sampling_workspace;
typedef enum {
    LIE_GPU_SAMPLE_NONE, LIE_GPU_SAMPLE_ARGMAX, LIE_GPU_SAMPLE_LINEAR,
    LIE_GPU_SAMPLE_SORTED, LIE_GPU_SAMPLE_SEGMENTED
} lie_gpu_sampling_route;
typedef struct {
    lie_gpu_sampling_route route;
    lie_gpu_launch_grid prepare, penalties, scatter, first, finish;
    size_t shared_bytes, partials, scratch_indices_offset;
    bool prepare_logits, apply_penalties, needs_ordering, tiled_argmax;
} lie_gpu_sampling_plan;
/* Preserve the donor's empty batched-argmax no-op and scratch-dependent
 * tiled/direct choice. Refusal leaves output unchanged. Sizes are in floats. */
bool lie_gpu_sampling_argmax_plan_make(size_t rows,size_t vocabulary,
    size_t scratch_floats,lie_gpu_sampling_plan *);
/* Policy routing only, no logit/probability arithmetic or RNG draw. Numerical
 * parameters retain the upstream entry contract; validate user policy earlier.
 * Uniforms must be finite [0,1); speculative proposals must have positive
 * finite F32 mass, positive temperature and non-greedy top-k settings. */
bool lie_gpu_sampling_plan_make(size_t vocabulary,
    const lie_gpu_sampling_parameters *,size_t penalty_count,size_t penalty_capacity,
    bool speculative,size_t draft_count,float draft_probability,
    double acceptance_uniform,double residual_uniform,lie_gpu_sampling_plan *);
bool lie_gpu_sampling_sort_plan_make(size_t vocabulary,lie_gpu_sampling_plan *);
/* Exact requested payload, including supplied SDK sort scratch; no SDK call.
 * This describes the legacy compatibility workspace, not a new owner. */
bool lie_gpu_sampling_workspace_bytes(size_t vocabulary,size_t penalty_capacity,
    size_t sort_temp_bytes,size_t *);
#ifdef __cplusplus
}
#endif
#endif
