/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MEMORY_H
#define LIE_CUDA_MEMORY_H
#include "lie/cache_pool.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_MEMORY_ABI 1u
typedef struct lie_cuda_memory lie_cuda_memory;
typedef struct {
    uint32_t abi_version,struct_bytes;
    lie_cache_pool_options pool;
    uint64_t metadata_budget_bytes;
} lie_cuda_memory_options;
typedef struct {
    lie_cache_pool_status pool;
    uint64_t metadata_bytes;
    uint32_t pins,failed;
} lie_cuda_memory_status;
/* One creator/current-device allocator and ordered compute queue, shared by
 * model/platform adapters. The pool retains the documented native allocation
 * algorithm. No inference thread or per-allocation completion event is added.
 * Queue users must pin, use only this queue, and retire all actual work/loans
 * before unpin. Metadata counters alone do not prove device completion. */
lie_status lie_cuda_memory_plan(const lie_cuda_memory_options *,uint64_t *,lie_error *);
/* Creates metadata/queue only, no device segment until allocate. A partial
 * failure can return a nonnull owner, retained for checked close. */
lie_status lie_cuda_memory_create(const lie_cuda_memory_options *,lie_cuda_memory **,lie_error *);
lie_status lie_cuda_memory_pin(lie_cuda_memory *,void **stream,lie_error *);
lie_status lie_cuda_memory_unpin(lie_cuda_memory *,lie_error *);
lie_status lie_cuda_memory_allocate(lie_cuda_memory *,uint64_t,void **,lie_error *);
lie_status lie_cuda_memory_retire(lie_cuda_memory *,lie_cache_buffer,lie_error *);
lie_status lie_cuda_memory_empty(lie_cuda_memory *,lie_error *);
lie_status lie_cuda_memory_snapshot(lie_cuda_memory *,lie_cuda_memory_status *,lie_error *);
/* No pins or allocation loans. Drain/release/destroy errors retain the owner.
 * Neither another device nor a foreign stream is touched. */
lie_status lie_cuda_memory_close(lie_cuda_memory **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
