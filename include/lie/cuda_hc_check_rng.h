/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_HC_CHECK_RNG_H
#define LIE_CUDA_HC_CHECK_RNG_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_HC_CHECK_RNG_ABI 1u
typedef enum {
    LIE_HC_CHECK_WORDS=0, LIE_HC_CHECK_NORMAL_F32, LIE_HC_CHECK_NORMAL_BF16,
    LIE_HC_CHECK_SCALE_BF16, LIE_HC_CHECK_BIAS_BF16
} lie_cuda_hc_check_rng_kind;
typedef struct {
    uint32_t abi_version,struct_bytes,kind,multiprocessors,max_threads_per_multiprocessor;
    uint64_t count,seed,offset;
    void *stream;lie_cuda_span output;
} lie_cuda_hc_check_rng_args;
typedef struct {
    uint32_t blocks,unroll;
    uint64_t output_bytes,counter_increment,next_offset;
} lie_cuda_hc_check_rng_plan;
/* Private HC qualification generator only, never model sampling. Exact
 * installed PyTorch CUDA Philox launch mapping and private counter progression.
 * Geometry comes from the caller's current device; no device query in plan.
 * WORDS preserves randint(-2^31,2^31-1,int64).to(int32); scale/bias preserve
 * separate F32 operations followed by BF16 rounding. No global RNG state. */
lie_status lie_cuda_hc_check_rng_layout(const lie_cuda_hc_check_rng_args *,lie_cuda_hc_check_rng_plan *,lie_error *);
lie_status lie_cuda_hc_check_rng_validate(const lie_cuda_hc_check_rng_args *,lie_cuda_hc_check_rng_plan *,lie_error *);
/* Enqueue only; caller commits next_offset once after a successful submission.
 * On any failed/partial submission, abandon this private RNG and drain before
 * retiring borrowed output/stream. No allocation, host wait or owner policy. */
lie_status lie_cuda_hc_check_rng_enqueue(const lie_cuda_hc_check_rng_args *,lie_error *);

typedef enum {
    LIE_HC_CHECK_RAW_WORDS,LIE_HC_CHECK_RAW_SCALES,LIE_HC_CHECK_RAW_BIASES,
    LIE_HC_CHECK_TILED_WORDS,LIE_HC_CHECK_TILED_SCALES,LIE_HC_CHECK_TILED_BIASES,
    LIE_HC_CHECK_FRAG_WORDS,LIE_HC_CHECK_FRAG_SCALES,LIE_HC_CHECK_FRAG_BIASES,
    LIE_HC_CHECK_PACK_COUNT
} lie_cuda_hc_check_pack_buffer;
typedef struct {
    uint32_t abi_version,struct_bytes;
    void *stream;lie_cuda_span buffers[LIE_HC_CHECK_PACK_COUNT];
} lie_cuda_hc_check_pack_args;
/* Exact original upmix self-check weight geometry N10240/K320/group32.
 * Raw words[N,40]/BF16 parameters[N,10] -> distinct tiled/fragment loans.
 * All nine used spans must be disjoint; raw inputs remain unchanged. */
lie_status lie_cuda_hc_check_pack_validate(const lie_cuda_hc_check_pack_args *,lie_error *);
lie_status lie_cuda_hc_check_pack_enqueue(const lie_cuda_hc_check_pack_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
