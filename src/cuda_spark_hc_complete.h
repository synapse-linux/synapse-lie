/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_SPARK_HC_COMPLETE_H
#define LIE_CUDA_SPARK_HC_COMPLETE_H

#include "cuda_spark_hc_gate_domain.h"
#include "lie/cuda_qwen4exp_hc_readout.h"

enum { LIE_SPARK_HC_COMPLETE_ROWS = 2048u };

/* Call after readout validation has verified extents and disjoint loans.
 * The complete CUDA body requires aligned source packets and no row tails. */
static inline int lie_cuda_hc_complete_eligible(const lie_cuda_qwen4exp_hc_readout_args *a) {
    return a->mode == LIE_CUDA_QMM_PREFILL && a->rows == LIE_SPARK_HC_COMPLETE_ROWS &&
        a->up.type == LIE_GGUF_F16 && a->up.rank == 2u &&
        a->up.dimensions[0] == 320u && a->up.dimensions[1] == 10240u &&
        a->up.encoded.data && !((uintptr_t)a->up.encoded.data % 32u) &&
        a->q8_partials.data && !((uintptr_t)a->q8_partials.data % 16u) &&
        a->q8_partials.bytes >= (uint64_t)LIE_SPARK_HC_COMPLETE_ROWS * 1284u;
}

#ifdef __cplusplus
extern "C" {
#endif
lie_status lie_cuda_hc_complete_prepare(lie_error *);
lie_status lie_cuda_hc_complete_enqueue_validated(const lie_cuda_qwen4exp_hc_readout_args *,lie_error *);
#ifdef __cplusplus
}
#endif

#endif
