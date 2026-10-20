/* SPDX-License-Identifier: MIT */
#ifndef LIE_HIP_QWEN_SMALL_H
#define LIE_HIP_QWEN_SMALL_H
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Owned HIP numerical boundary. Canonical GGUF F32/F16/BF16 storage IDs;
 * stream is a borrowed HIP stream, with no HIP/upstream type in the C ABI.
 * Enqueues the preserved scalar/wave kernels and existing HC specializations.
 * No allocation, synchronization, conversion, CPU forward or alternate policy.
 * false refuses invalid host binding before enqueue; true is enqueue only,
 * not proof of completed GPU work. Callers retain normal completion checks. */
bool lie_hip_qwen_small_gemm(const void *weights,uint32_t storage_type,
    const float *input,float *output,uint32_t rows,uint32_t m,uint32_t k,void *stream);
/* Persistent predictor cache preparation: retain the generic row reduction
 * at every row count, bypassing scalar-only HC reduction specializations. */
bool lie_hip_qwen_small_gemm_rows(const void *weights,uint32_t storage_type,
    const float *input,float *output,uint32_t rows,uint32_t m,uint32_t k,void *stream);
/* Opt-in gfx1151 fixed-shape F16 cache HC path. Full groups of eight use
 * aligned packed loads; all other shapes/alignment/tails use the rows path.
 * This is a diagnostic candidate, not default or performance qualification. */
bool lie_hip_qwen_small_gemm_rows_hc_packed(const void *weights,uint32_t storage_type,
    const float *input,float *output,uint32_t rows,uint32_t m,uint32_t k,void *stream);
#ifdef __cplusplus
}
#endif
#endif
