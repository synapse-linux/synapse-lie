/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_COPY_H
#define LIE_CUDA_COPY_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Generic exact even-byte DEVICE copy on a borrowed ordered stream. Requires
 * an immutable, aligned, disjoint U32 guard. Nonzero guard suppresses reads and
 * writes. No allocation, event, wait, state commit or model dependency.
 * Exact self-copy is a no-op; partial overlap refuses before submission.
 * Keep source/destination/guard alive through actual completion or drain. */
lie_status lie_cuda_copy_guard_validate(lie_cuda_span,lie_cuda_span,uint64_t,lie_cuda_span,void *,lie_error *);
lie_status lie_cuda_copy_guard_enqueue(lie_cuda_span,lie_cuda_span,uint64_t,lie_cuda_span,void *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
