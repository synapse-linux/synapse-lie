/* SPDX-License-Identifier: MIT */
#ifndef LIE_GPU_SCRATCH_H
#define LIE_GPU_SCRATCH_H
#include "lie/status.h"
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_GPU_SCRATCH_ABI 1u
#define LIE_GPU_SCRATCH_ALIGNMENT 256u
#define LIE_GPU_SCRATCH_INITIAL_BYTES ((size_t)256u << 20)
typedef struct lie_gpu_scratch lie_gpu_scratch;
typedef struct {
    void *context;
    void *(*allocate)(void *, size_t);
    void (*release)(void *, void *);
} lie_gpu_scratch_allocator;
typedef struct {
    void *context;
    lie_status (*select_device)(void *, uint32_t, lie_error *);
    lie_status (*drain)(void *, uint32_t, lie_error *);
    /* Allocation failure publishes no resource. Release failure retains it.
     * Addresses are opaque device addresses; the C owner never dereferences them. */
    lie_status (*allocate)(void *, size_t, void **, lie_error *);
    lie_status (*release)(void *, void *, lie_error *);
} lie_gpu_scratch_operations;
typedef struct {
    uint32_t abi_version, struct_bytes;
    size_t metadata_budget; /* Zero retains the original unbounded metadata. */
    lie_gpu_scratch_allocator allocator;
} lie_gpu_scratch_options;
typedef struct {
    uint32_t device;
    void *stream; /* Borrowed, including the backend's null/default stream. */
    size_t capacity, used, loans, loan_capacity, metadata_bytes;
    uint64_t allocations, growths;
    bool closing;
} lie_gpu_scratch_info;
/* One explicit device/stream root per creator thread. No global registry,
 * backend calls or arena allocation during open. Callbacks must not throw or
 * reenter. Device selection is preserved on every successful allocation path. */
lie_status lie_gpu_scratch_open(uint32_t, void *, const lie_gpu_scratch_operations *,
    const lie_gpu_scratch_options *, lie_gpu_scratch **, lie_error *);
lie_status lie_gpu_scratch_bind(lie_gpu_scratch *, uint32_t, void *, lie_error *);
lie_status lie_gpu_scratch_take(lie_gpu_scratch *, size_t, void **, size_t *, lie_error *);
/* Reverse-order release is CPU metadata only. It does not retire GPU users.
 * As in the original pool, the supplied size is not an allocation identity. */
lie_status lie_gpu_scratch_release(lie_gpu_scratch *, void *, lie_error *);
lie_status lie_gpu_scratch_inspect(lie_gpu_scratch *, lie_gpu_scratch_info *, lie_error *);
/* Caller first retires graphs and any future consumers. Close drains queued
 * work before release; failed drain/free retains the root for retry. A close
 * with outstanding loans starts retirement: only release/inspect/close remain.
 * Growth also preserves the original device drain/free/allocate order. */
lie_status lie_gpu_scratch_close(lie_gpu_scratch **, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
