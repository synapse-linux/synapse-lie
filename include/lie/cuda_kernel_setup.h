/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_KERNEL_SETUP_H
#define LIE_CUDA_KERNEL_SETUP_H
#include "lie/kernel_setup.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Shared C17 CUDA binding for the backend-neutral setup registry. The caller
 * preserves the current device/context/module and parent loan lifetime.
 * A NULL registry retains per-call SDK setup. No kernel, allocation, stream,
 * completion or State publication is owned here. A retained callback failure
 * follows the registry's poison/drain contract. No CUDA types cross this ABI. */
lie_status lie_cuda_kernel_setup_shared(lie_kernel_setup *,const void *,uint64_t,lie_error *);
/* Same lifetime contract. Query max(1,active blocks per processor) * processor
 * count for this exact kernel/block-thread/shared-byte geometry. Matching
 * parent queries reuse that result. NULL performs the queries each time.
 * Output is positive and U32-representable; it changes only on success. */
lie_status lie_cuda_kernel_setup_capacity(lie_kernel_setup *,const void *,uint32_t,uint32_t,uint64_t *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
