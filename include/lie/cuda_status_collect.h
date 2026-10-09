/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_STATUS_COLLECT_H
#define LIE_CUDA_STATUS_COLLECT_H
#include "lie/cuda_qmm.h"
#ifdef __cplusplus
extern "C" {
#endif
#define LIE_CUDA_STATUS_COLLECT_ABI 1u
/* One immutable device U32 array. The descriptor itself is copied from
 * pinned HOST storage to caller-owned DEVICE storage on the compute queue. */
typedef struct {
    const uint32_t *words;
    uint32_t count;
} lie_cuda_status_source;
typedef struct {
    uint32_t abi_version,struct_bytes,count,capacity;
    void *stream;
    lie_cuda_status_source *host_sources; /* pinned HOST [capacity] */
    lie_cuda_span device_sources;         /* DEVICE [capacity] */
    lie_cuda_span device_result;          /* DEVICE U32[1] */
    uint32_t *host_result;                /* pinned HOST U32[1] */
} lie_cuda_status_collect_args;
/* A generic inference-core seal: OR all status words after their producers
 * on the SAME queue, then copy one U32 to pinned HOST. Enqueue does not wait,
 * own memory, or declare output valid. Retain all source arrays, descriptors,
 * result buffers and stream through a subsequent completion frontier. Only
 * after successful completion may the owner read host_result; zero permits
 * publication, nonzero poisons the candidate. Reuse only after retirement.
 * This is a separate diagnostic launch, not original model arithmetic. */
lie_status lie_cuda_status_collect_validate(const lie_cuda_status_collect_args *,lie_error *);
lie_status lie_cuda_status_collect_enqueue(const lie_cuda_status_collect_args *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
