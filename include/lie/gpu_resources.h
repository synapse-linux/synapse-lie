/* SPDX-License-Identifier: MIT */
#ifndef LIE_GPU_RESOURCES_H
#define LIE_GPU_RESOURCES_H
#include "lie/host_allocator.h"
#include "lie/status.h"
#include <stdbool.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_GPU_RESOURCES_ABI 1u
typedef struct lie_gpu_resources lie_gpu_resources;
typedef enum {
    LIE_GPU_DEVICE, LIE_GPU_PINNED, LIE_GPU_STREAM, LIE_GPU_EVENT, LIE_GPU_BLAS
} lie_gpu_resource_kind;
enum {LIE_GPU_RESOURCE_MAPPED=1u, LIE_GPU_RESOURCE_DISABLE_TIMING=1u,
      LIE_GPU_RESOURCE_NONBLOCKING=1u};
typedef struct {
    lie_gpu_resource_kind kind;
    size_t bytes;
    uint32_t flags, release_order;
    bool zero;
} lie_gpu_resource_request;
typedef struct {
    void *context;
    /* Every returned address, including one from a failed operation, transfers
     * to C17. Failed release retains the exact resource. No callbacks throw. */
    lie_status (*allocate)(void *, const lie_gpu_resource_request *, void **, lie_error *);
    lie_status (*zero)(void *, lie_gpu_resource_kind, void *, size_t, void *stream,
        bool asynchronous, lie_error *);
    lie_status (*release)(void *, lie_gpu_resource_kind, void *, lie_error *);
    lie_status (*drain)(void *, void *stream, lie_error *);
} lie_gpu_resource_operations;
typedef struct {
    uint32_t abi_version, struct_bytes;
    size_t metadata_budget;
    uint64_t device_budget, pinned_budget; /* Zero preserves unbounded admission. */
    lie_host_allocator allocator;
} lie_gpu_resource_options;
typedef struct {
    uint32_t device;
    void *stream;
    size_t resources, metadata_bytes;
    uint64_t device_bytes, pinned_bytes, failed_requests;
    bool failed, closing, drained;
} lie_gpu_resource_info;
/* Creator-thread C17 owner. Open performs no backend call. Stream is borrowed
 * unless separately acquired as LIE_GPU_STREAM. No process-global registry. */
lie_status lie_gpu_resources_open(uint32_t, void *, const lie_gpu_resource_operations *,
    const lie_gpu_resource_options *, lie_gpu_resources **, lie_error *);
lie_status lie_gpu_resources_bind_stream(lie_gpu_resources *, void *, lie_error *);
/* Optional vendor binding leaf; C17 validates the registered BLAS handle and
 * creator/active state before passing this owner's bound queue to the leaf. */
typedef lie_status (*lie_gpu_blas_binding)(void *, void *, void *, lie_error *);
lie_status lie_gpu_resources_bind_blas(lie_gpu_resources *, void *,
    lie_gpu_blas_binding, void *, lie_error *);
/* Explicit queue synchronization without closing the resource owner. */
lie_status lie_gpu_resources_synchronize(lie_gpu_resources *, lie_error *);
/* An owner-side scope borrows this root across numerical/client callbacks.
 * Retirement and individual release refuse while scopes remain. No SDK call,
 * allocation or cross-thread ownership transfer; end is allowed after poison. */
lie_status lie_gpu_resources_begin_scope(lie_gpu_resources *, lie_error *);
lie_status lie_gpu_resources_end_scope(lie_gpu_resources *, lie_error *);
/* Reserve metadata/admission first, then backend allocation and optional zero.
 * Failure preserves public output; a partial/failed-zero allocation stays owned.
 * Equal release_order values close in original acquisition order. */
lie_status lie_gpu_resources_take(lie_gpu_resources *, const lie_gpu_resource_request *,
    void **out, lie_error *);
/* Original Alloc<T>: max(1,count)*element_bytes, device allocation then zero.
 * Checked overflow/refusal reaches no backend. Actual byte output is optional. */
lie_status lie_gpu_resources_array(lie_gpu_resources *, size_t count, size_t element_bytes,
    uint32_t release_order, void **out, size_t *actual, lie_error *);
lie_status lie_gpu_resources_zero(lie_gpu_resources *, void *, size_t, lie_error *);
/* Asynchronous zero is restricted to this owner's bound queue, including a
 * bound default queue. Close concretely drains that queue before release. */
lie_status lie_gpu_resources_zero_async(lie_gpu_resources *, void *, size_t,
    void *stream, lie_error *);
/* NULL release is a no-op. With drain=false the caller has already retired all
 * consumers, including graphs and other queues. Failed release retains owner
 * and address for retry; new allocations/zero are refused after backend faults. */
lie_status lie_gpu_resources_release(lie_gpu_resources *, void *, bool drain, lie_error *);
lie_status lie_gpu_resources_inspect(lie_gpu_resources *, lie_gpu_resource_info *, lie_error *);
/* Device-free ownership check for a nonempty subspan of a registered device or
 * pinned allocation. Does not establish accessibility, immutability or GPU
 * completion. Refuses integer overflow and bytes beyond the registered extent. */
lie_status lie_gpu_resources_validate_span(lie_gpu_resources *,
    lie_gpu_resource_kind, const void *, size_t, lie_error *);
/* Checked child-root retirement can call prepare_close before closing matrix/
 * scratch children. All graphs/readers must first retire. Closing refuses new
 * work, drains once, and retains every failed resource for retry. */
lie_status lie_gpu_resources_prepare_close(lie_gpu_resources *, lie_error *);
lie_status lie_gpu_resources_close(lie_gpu_resources **, lie_error *);
#ifdef __cplusplus
}
#endif
#endif
