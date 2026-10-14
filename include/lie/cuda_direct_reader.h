/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_DIRECT_READER_H
#define LIE_CUDA_DIRECT_READER_H
#include "lie/cuda_memory.h"
#include "lie/direct_reader.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct lie_cuda_direct_reader lie_cuda_direct_reader;
/* Model-independent CUDA backend for the pinned two-slot original Reader.
 * Borrows one creator-owned shared memory queue; no model payload or worker
 * is read/started by create. Budget includes the caller's fallback envelope.
 * Partial creation returns a handle for checked close. */
lie_status lie_cuda_direct_reader_create(lie_cuda_memory *,uint64_t budget,
    lie_cuda_direct_reader **,lie_error *);
/* Borrow until checked close; source and ReadAhead users must close first. */
lie_direct_reader *lie_cuda_direct_reader_reader(lie_cuda_direct_reader *);
/* Creator-only startup barrier after a completed Reader upload batch, before
 * consumers use tensors on the shared compute queue. Refuses active host-read
 * callbacks; device submissions are serialized by the creator contract. */
lie_status lie_cuda_direct_reader_synchronize(lie_cuda_direct_reader *,lie_error *);
lie_status lie_cuda_direct_reader_close(lie_cuda_direct_reader **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
