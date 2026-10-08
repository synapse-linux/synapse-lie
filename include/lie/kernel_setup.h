/* SPDX-License-Identifier: MIT */
#ifndef LIE_KERNEL_SETUP_H
#define LIE_KERNEL_SETUP_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_KERNEL_SETUP_ABI 1u
typedef struct lie_kernel_setup lie_kernel_setup;
typedef enum { LIE_KERNEL_SETUP_SHARED_LIMIT=1,
               LIE_KERNEL_SETUP_LAUNCH_CAPACITY=2 } lie_kernel_setup_property;
typedef struct {
    uint32_t abi_version,struct_bytes,max_entries,reserved;
    uint64_t metadata_budget_bytes;
} lie_kernel_setup_options;
typedef struct {
    uint32_t capacity,entries,configured,failed,busy;
    lie_status last_status;
    uint64_t requests,hits,attempts,owned_metadata_bytes,reserved_metadata_bytes;
} lie_kernel_setup_status;
/* One creator-owned, bounded setup registry per backend/module/context lifetime.
 * Symbols are opaque keys, never dereferenced here. A property/value is immutable
 * after its successful synchronous callback; matching hits execute no callback.
 * The callback and userdata are borrowed only for this call, never retained.
 * It must perform exactly the requested setup and cannot reenter this owner.
 * Failures retain the exact attempted key/value and poison further setup.
 * This is HOST setup metadata, not asynchronous work or inference completion. */
typedef lie_status (*lie_kernel_setup_callback)(void *,const void *,uint32_t,uint64_t,lie_error *);
/* Query callbacks publish one positive immutable result for an opaque launch
 * parameter. The result pointer is call-local; neither it nor userdata may be
 * retained. The core owns only metadata, with no SDK or numerical dependency. */
typedef lie_status (*lie_kernel_setup_query_callback)(void *,const void *,uint32_t,uint64_t,uint64_t *,lie_error *);
lie_status lie_kernel_setup_plan(const lie_kernel_setup_options *,uint64_t *,lie_error *);
/* Allocation failure can return a partial owner, retained for checked close. */
lie_status lie_kernel_setup_create(const lie_kernel_setup_options *,lie_kernel_setup **,lie_error *);
/* Checked pointer loan only; the parent supplies the lifetime pin. The empty
 * destination must not alias owner metadata or the error destination. */
lie_status lie_kernel_setup_borrow(lie_kernel_setup *,lie_kernel_setup **,lie_error *);
lie_status lie_kernel_setup_require(lie_kernel_setup *,const void *,uint32_t,uint64_t,
    lie_kernel_setup_callback,void *,lie_error *);
/* Matching symbol/property/parameter hits return the retained result without a
 * callback. A changed parameter refuses reuse; failed queries poison the same
 * parent. Output/error storage must be disjoint from each other and metadata.
 * The output remains untouched on refusal, including after a partial callback. */
lie_status lie_kernel_setup_query(lie_kernel_setup *,const void *,uint32_t,uint64_t,
    lie_kernel_setup_query_callback,void *,uint64_t *,lie_error *);
lie_status lie_kernel_setup_snapshot(lie_kernel_setup *,lie_kernel_setup_status *,lie_error *);
/* The backend parent retires every user before close. No SDK handle, tensor,
 * callback or context is destroyed by the generic registry. */
lie_status lie_kernel_setup_close(lie_kernel_setup **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
