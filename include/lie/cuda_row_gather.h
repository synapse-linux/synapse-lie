/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_ROW_GATHER_H
#define LIE_CUDA_ROW_GATHER_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_ROW_GATHER_ABI 1u
/* Generic first-dimension DEVICE index_select for contiguous BF16 or F32
 * rows. I64 indices and U32 status are caller-owned GPU loans. The first
 * call clears status; later calls may share it without erasing a prior fault.
 * Destination is disjoint from source, indices and status. Success enqueues
 * work but does not prove indices valid or outputs complete. */
typedef struct {
    uint32_t abi_version,struct_bytes,source_rows,selected_rows,row_elements;
    uint32_t element_bytes,clear_status;
    void *stream;
    lie_cuda_span source,indices,destination,status;
} lie_cuda_row_gather_args;
typedef struct {uint64_t source,indices,destination,status;} lie_cuda_row_gather_sizes;
lie_status lie_cuda_row_gather_validate(const lie_cuda_row_gather_args *,lie_cuda_row_gather_sizes *,lie_error *);
lie_status lie_cuda_row_gather_enqueue(const lie_cuda_row_gather_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
