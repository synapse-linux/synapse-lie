/* SPDX-License-Identifier: MIT */
#ifndef LIE_MATRIX_RUNTIME_H
#define LIE_MATRIX_RUNTIME_H
#include "lie/status.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_MATRIX_RUNTIME_ABI 1u
/* Exact canonical storage and dimensions. Variant is a model/backend-owned
 * implementation ID. No provider/library types, bucket, live tuning or eviction. */
typedef struct {uint32_t variant,storage,m,n,k;bool cached;} lie_matrix_plan;
typedef struct lie_matrix_runtime lie_matrix_runtime;
typedef struct {
    void *context;
    void *(*allocate)(void *,size_t);
    void (*release)(void *,void *);
} lie_matrix_allocator;
typedef struct {
    size_t context_bytes,plan_bytes,context_alignment,plan_alignment;
    lie_status (*open)(void *context,void *stream,lie_error *);
    lie_status (*make_plan)(void *context,void *plan,const lie_matrix_plan *,lie_error *);
    lie_status (*execute)(void *context,void *plan,const lie_matrix_plan *,
        const void *weights,const void *input,float *output,lie_error *);
    lie_status (*close_plan)(void *context,void *plan,lie_error *);
    lie_status (*close)(void *context,lie_error *);
} lie_matrix_operations;
typedef struct {
    uint32_t abi_version,struct_bytes;
    size_t metadata_budget; /* Zero preserves the old unbounded exact-shape cache. */
    lie_matrix_allocator allocator;
} lie_matrix_runtime_options;
typedef struct {
    size_t metadata_bytes,nodes,ready_plans;
    uint64_t submissions,hits,misses,plan_failures,close_failures;
    bool ready,closing;
} lie_matrix_runtime_info;
/* All hooks run synchronously on the creator and must not throw/reenter.
 * C17 allocates zeroed max_align_t storage; callbacks own only the vendor
 * resources constructed in it. A failing open publishes a closable partial
 * owner; an allocation failure before ownership leaves *out unchanged.
 * Stream is borrowed until close, never allocated/synchronized by this owner. */
lie_status lie_matrix_runtime_open(const lie_matrix_operations *,void *stream,
    const lie_matrix_runtime_options *,lie_matrix_runtime **out,lie_error *);
lie_status lie_matrix_runtime_execute(lie_matrix_runtime *,const lie_matrix_plan *,
    const void *weights,const void *input,float *output,lie_error *);
lie_status lie_matrix_runtime_inspect(lie_matrix_runtime *,lie_matrix_runtime_info *,lie_error *);
/* Caller must first retire queued consumers/graphs. Partial close clears only
 * successfully released resources; failures retain owner/storage for retry and
 * forbid further submissions. No hidden queue drain or GPU completion claim. */
lie_status lie_matrix_runtime_close(lie_matrix_runtime **,lie_error *);
/* Transitional destructor compatibility ONLY: attempts all releases then drops
 * host storage even on vendor failure, as the former C++ destructor did. Error
 * status is returned; this is not checked retirement or GPU fault qualification.
 * Remove this bridge when the model's final shared-root close is owned C17. */
lie_status lie_matrix_runtime_release_legacy(lie_matrix_runtime **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
