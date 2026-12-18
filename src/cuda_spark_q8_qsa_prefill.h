/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_SPARK_Q8_QSA_PREFILL_H
#define LIE_CUDA_SPARK_Q8_QSA_PREFILL_H
#include "lie/cuda_q8_0_mm.h"
#include <stdio.h>

enum {
    LIE_SPARK_QSA_M = 2048, LIE_SPARK_QSA_N = 13952, LIE_SPARK_QSA_K = 2560,
    LIE_SPARK_QSA_OUT_N = 2560, LIE_SPARK_QSA_OUT_K = 6144,
    LIE_SPARK_SHARED_DOWN_N = 2560, LIE_SPARK_SHARED_DOWN_K = 640,
    LIE_SPARK_QSA_TILE = 128
};

static inline int lie_spark_q8_fixed_prefill_selected(const lie_cuda_q8_0_mm_args *a,
    lie_cuda_span codes, lie_cuda_span scales, lie_cuda_q8_pack_layout layout) {
    return a && a->mode == LIE_CUDA_QMM_PREFILL && a->m == LIE_SPARK_QSA_M &&
        a->input_stride == a->k &&
        !a->output_f32 && (uintptr_t)a->x.data % 16u == 0 &&
        (uintptr_t)a->output.data % 4u == 0 && codes.data && scales.data &&
        layout == LIE_CUDA_Q8_PACK_GROUP_MAJOR;
}

static inline int lie_spark_q8_qsa_prefill_selected(const lie_cuda_q8_0_mm_args *a,
    lie_cuda_span codes, lie_cuda_span scales, lie_cuda_span guard, lie_cuda_q8_pack_layout layout) {
    return lie_spark_q8_fixed_prefill_selected(a, codes, scales, layout) &&
        (guard.data ? a->n == LIE_SPARK_QSA_OUT_N && a->k == LIE_SPARK_QSA_OUT_K :
                      !guard.bytes && a->n == LIE_SPARK_QSA_N && a->k == LIE_SPARK_QSA_K);
}

static inline int lie_spark_q8_shared_down_prefill_selected(const lie_cuda_q8_0_mm_args *a,
    lie_cuda_span codes, lie_cuda_span scales, lie_cuda_span guard, lie_cuda_q8_pack_layout layout) {
    return lie_spark_q8_fixed_prefill_selected(a, codes, scales, layout) && guard.data &&
        a->n == LIE_SPARK_SHARED_DOWN_N && a->k == LIE_SPARK_SHARED_DOWN_K;
}

static inline lie_status lie_spark_q8_fixed_prefill_validate_loans(const lie_cuda_q8_0_mm_args *a,
    lie_cuda_span codes, lie_cuda_span scales, lie_cuda_span guard, lie_error *e) {
    lie_cuda_q8_0_mm_sizes matrix;
    lie_status status = guard.data ? lie_cuda_q8_0_mm_guard_validate(a, guard, &matrix, e) :
                                    lie_cuda_q8_0_mm_validate(a, &matrix, e);
    if (status != LIE_OK) return status;
    lie_cuda_q8_0_pack_sizes packed;
    status = lie_cuda_q8_0_pack_plan(a->n, a->k, &packed, e);
    if (status != LIE_OK) return status;
    const lie_cuda_span regions[] = {
        {a->x.data, matrix.input_bytes}, {a->weights.data, matrix.weight_bytes},
        {a->output.data, matrix.output_bytes}, {guard.data, guard.data ? sizeof(uint32_t) : 0u},
        codes, scales
    };
    if (codes.bytes == packed.code_bytes && scales.bytes == packed.scale_bytes &&
        (uintptr_t)codes.data % 16u == 0 && (uintptr_t)scales.data % 16u == 0 &&
        codes.bytes <= UINTPTR_MAX - (uintptr_t)codes.data &&
        scales.bytes <= UINTPTR_MAX - (uintptr_t)scales.data) {
        for (size_t i = 4; i < sizeof(regions) / sizeof(regions[0]); ++i) {
            for (size_t j = 0; j < i; ++j) {
                if (!regions[j].bytes) continue;
                const uintptr_t x = (uintptr_t)regions[i].data;
                const uintptr_t y = (uintptr_t)regions[j].data;
                if (x < y ? y - x < regions[i].bytes : x - y < regions[j].bytes) {
                    if (e) snprintf(e->message, sizeof(e->message), "Q8 packed prefill loans overlap");
                    return LIE_INVALID;
                }
            }
        }
        return LIE_OK;
    }
    if (e) snprintf(e->message, sizeof(e->message), "Invalid Q8 packed prefill extent or alignment");
    return LIE_INVALID;
}

static inline lie_status lie_spark_q8_qsa_prefill_validate(const lie_cuda_q8_0_mm_args *a,
    lie_cuda_span codes, lie_cuda_span scales, lie_cuda_span guard, lie_error *e) {
    if (!lie_spark_q8_qsa_prefill_selected(a, codes, scales, guard, lie_cuda_q8_0_pack_layout()))
        return LIE_UNSUPPORTED;
    return lie_spark_q8_fixed_prefill_validate_loans(a, codes, scales, guard, e);
}

static inline lie_status lie_spark_q8_shared_down_prefill_validate(const lie_cuda_q8_0_mm_args *a,
    lie_cuda_span codes, lie_cuda_span scales, lie_cuda_span guard, lie_error *e) {
    if (!lie_spark_q8_shared_down_prefill_selected(a, codes, scales, guard, lie_cuda_q8_0_pack_layout()))
        return LIE_UNSUPPORTED;
    return lie_spark_q8_fixed_prefill_validate_loans(a, codes, scales, guard, e);
}

#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_spark_q8_qsa_prefill_enqueue(const lie_cuda_q8_0_mm_args *,
    lie_cuda_span codes, lie_cuda_span scales, lie_cuda_span guard, lie_error *);
lie_status lie_spark_q8_shared_down_prefill_enqueue(const lie_cuda_q8_0_mm_args *,
    lie_cuda_span codes, lie_cuda_span scales, lie_cuda_span guard, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
