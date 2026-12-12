/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_SPARK_IQ2_LARGE_BOUND_H
#define LIE_CUDA_SPARK_IQ2_LARGE_BOUND_H
#include "cuda_spark_iq2_header_cache.h"
/* The two CUDA translation units can each retain the original 2 KiB grid
 * and its 4 KiB BF16 pair table. These bytes are charged at model admission. */
#define LIE_CUDA_IQ2_PREFILL_TABLE_BYTES UINT64_C(12288)
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_cuda_iq2_large_bound_prepare(lie_error *);
lie_status lie_cuda_iq2_small_k32_scale_cache_prepare(lie_error *);
/* Both continuations borrow the validated loans until stream completion.
 * The small operator clears status once. The large operator keeps it sticky. */
lie_status lie_cuda_iq2_small_k32_scale_cache_small_enqueue(
    const lie_cuda_qwen4exp_gate_up_args *,
    const lie_cuda_qwen4exp_gate_up_sizes *, lie_error *);
lie_status lie_cuda_iq2_large_bound_enqueue_validated(
    const lie_cuda_qwen4exp_gate_up_args *,
    const lie_cuda_qwen4exp_gate_up_sizes *, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
