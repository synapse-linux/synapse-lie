/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_GRAPH_CONTRACT_H
#define LIE_CUDA_QWEN4EXP_GRAPH_CONTRACT_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Pure host key policy for the runtime's decode graph cache. Cache allocations
 * grow from 256 positions in 8192-position steps; graph keys must distinguish
 * each allocation generation because captures retain its device addresses. */
lie_status lie_cuda_qwen4exp_graph_cache_plan(uint32_t logical_capacity,
    uint32_t reserve_positions,uint32_t *physical_limit,uint32_t *cache_slots,
    lie_error *);
lie_status lie_cuda_qwen4exp_graph_cache_slot(uint32_t physical_limit,
    uint32_t cache_capacity,uint32_t *slot,lie_error *);
/* Returns a stable upper context bound no larger than the active cache. */
lie_status lie_cuda_qwen4exp_graph_context_bucket(uint32_t cache_capacity,
    uint32_t end,uint32_t *bucket,lie_error *);

#ifdef __cplusplus
}
#endif
#endif
