/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_SPARK_PREFILL_TEST_H
#define LIE_CUDA_SPARK_PREFILL_TEST_H
#include "lie/cuda_q8_0_mm.h"
#include "lie/cuda_qwen4exp_scalar_mm.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Private GPU differential controls, only built with numeric fixtures. */
lie_status lie_test_q8_0_mm_legacy_prefill_enqueue(const lie_cuda_q8_0_mm_args *,lie_cuda_span,lie_error *);
lie_status lie_test_q8_0_mm_prefill_tile_enqueue(const lie_cuda_q8_0_mm_args *,lie_cuda_span,unsigned,lie_error *);
lie_status lie_test_native_mm_legacy_prefill_enqueue(const lie_cuda_qwen4exp_scalar_mm_args *,lie_error *);
lie_status lie_test_native_mm_prefill_tile_enqueue(const lie_cuda_qwen4exp_scalar_mm_args *,unsigned,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
