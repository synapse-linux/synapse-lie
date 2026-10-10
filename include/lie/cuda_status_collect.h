/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_STATUS_COLLECT_H
#define LIE_CUDA_STATUS_COLLECT_H
#include "lie/cuda_qmm.h"
#include "lie/cuda_memory.h"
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
/* A same-stream series can retain the OR across windows. Stage copies the
 * pinned descriptors before the caller records its reusable staging event;
 * finish reduces produced statuses and optionally reports once at the final
 * completion. reset=1 starts a series; report=1 copies the aggregate to HOST.
 * Neither function waits for CUDA execution. */
lie_status lie_cuda_status_collect_stage_enqueue(const lie_cuda_status_collect_args *,
    uint32_t reset,lie_error *);
lie_status lie_cuda_status_collect_finish_enqueue(const lie_cuda_status_collect_args *,
    uint32_t report,lie_error *);
/* Reusable C17 resource owner. Its device arrays use the shared memory queue;
 * one pinned HOST allocation holds descriptors and the result word. Borrow
 * only on the creator/current device, once prior work has retired. Close
 * drains the queue before either allocation is released. */
typedef struct lie_cuda_status_collector lie_cuda_status_collector;
lie_status lie_cuda_status_collector_plan(uint32_t capacity,uint64_t *device_bytes,
    uint64_t *pinned_bytes,lie_error *);
lie_status lie_cuda_status_collector_create(lie_cuda_memory *,uint32_t capacity,
    uint64_t device_budget_bytes,lie_cuda_status_collector **,lie_error *);
lie_status lie_cuda_status_collector_borrow(lie_cuda_status_collector *,
    lie_cuda_status_collect_args *,lie_error *);
lie_status lie_cuda_status_collector_close(lie_cuda_status_collector **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
