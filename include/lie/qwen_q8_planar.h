/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_Q8_PLANAR_H
#define LIE_QWEN_Q8_PLANAR_H
#include "lie/qwen_matrix.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Immutable lossless mirror: eight int32 code words followed by one uint16
 * scale per original Q8_0 block. Planning neither allocates nor owns storage.
 * The caller budgets original and mirror simultaneously and retires every
 * consumer/graph before freeing either. Packing is model-level, not per token.
 * This experimental descriptor does not enable a runtime route by itself. */
typedef struct {
    uint32_t abi_version,m,k,blocks,pack_grid,vector_grid,input_stride;
    size_t source_bytes,codes_bytes,scales_offset,scales_bytes,mirror_bytes;
} lie_qwen_q8_planar_plan;
bool lie_qwen_q8_planar_plan_make(size_t m,size_t k,size_t mirror_budget,
    lie_qwen_q8_planar_plan *);
bool lie_qwen_q8_planar_plan_valid(const lie_qwen_q8_planar_plan *);
/* Reached vocabulary-only singleton AR envelope; no prefill/MTP batching.
 * Unsupported requests and malformed descriptors return false. */
bool lie_qwen_q8_planar_vocabulary_eligible(const lie_qwen_dense_request *,
    const lie_qwen_q8_planar_plan *);
#ifdef __cplusplus
}
#endif
#endif
