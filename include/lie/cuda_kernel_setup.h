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
#ifdef __cplusplus
}
#endif
#endif
