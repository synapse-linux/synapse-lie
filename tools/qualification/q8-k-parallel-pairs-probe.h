/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q8_K_PARALLEL_PAIRS_PROBE_H
#define LIE_QUALIFY_Q8_K_PARALLEL_PAIRS_PROBE_H
#include "q8-k-parallel-pairs-binding.h"
#ifdef __cplusplus
extern "C" {
#endif
int lie_qualify_q8_k_parallel_pairs(const lie_q8_k_parallel_pairs_binding *,
    const lie_qwen_dense_request *,void *stream);
#ifdef __cplusplus
}
#endif
#endif
