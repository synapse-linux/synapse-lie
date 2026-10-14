/* SPDX-License-Identifier: MIT */
/* Private GPU-fixture reference mode; absent when CUDA numeric tests are off. */
#ifndef LIE_CUDA_SPARK_CLUSTER_TEST_H
#define LIE_CUDA_SPARK_CLUSTER_TEST_H
#include "lie/cuda_q8_0_mm.h"
#include "lie/cuda_qwen4exp_scalar_mm.h"
#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_test_q8_0_mm_buffered_enqueue(
    const lie_cuda_q8_0_mm_args *,lie_cuda_span,lie_error *);
lie_status lie_test_native_mm_buffered_enqueue(
    const lie_cuda_qwen4exp_scalar_mm_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
