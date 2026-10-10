/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_COMPLETION_H
#define LIE_CUDA_COMPLETION_H
#include "lie/wake.h"
#ifdef __cplusplus
extern "C" {
#endif
/* Reusable completion bridge for one borrowed nondefault CUDA stream. No
 * model/HTTP types and no LIE completion thread. Stream MUST outlive bridge.
 * Creator/current-device only; the runtime callback only signals lie_wake. */
typedef struct lie_cuda_completion lie_cuda_completion;
typedef enum { LIE_CUDA_COMPLETION_IDLE,LIE_CUDA_COMPLETION_ARMED,LIE_CUDA_COMPLETION_READY,LIE_CUDA_COMPLETION_FAILED } lie_cuda_completion_phase;
typedef struct { const lie_cuda_completion *owner;uint64_t generation; } lie_cuda_completion_ticket;
typedef struct {
    lie_cuda_completion_phase phase;uint64_t generation,completed,queries,notifications,watchdog_ticks;
} lie_cuda_completion_state;
size_t lie_cuda_completion_storage(void);
/* Budget covers both host objects, excluding CUDA/OS resources. Partial
 * failure may retain a poisoned handle; close before releasing the stream. */
lie_status lie_cuda_completion_create(void *stream,const lie_wake_options *,lie_cuda_completion **,lie_error *);
/* Record the event BEFORE the notification callback. Success is submission,
 * not completion. No allocation/wait; caller retains all producer buffers.
 * This host-managed bridge is not a CUDA Graph capture operation. */
lie_status lie_cuda_completion_arm(lie_cuda_completion *,lie_cuda_completion_ticket *,lie_error *);
int lie_cuda_completion_fd(const lie_cuda_completion *,unsigned kind);
/* Drain both descriptors, then query the event on its owner. Timer fallback
 * detects CUDA errors even when the runtime suppresses the host callback.
 * A timer alone never completes or cancels work. READY is sticky until retire. */
lie_status lie_cuda_completion_observe(lie_cuda_completion *,lie_cuda_completion_ticket,uint32_t *done,lie_error *);
lie_status lie_cuda_completion_snapshot(lie_cuda_completion *,lie_cuda_completion_state *,lie_error *);
/* Borrowed original queue identity, checked on creator/current device. Refusal
 * preserves output; no queue/event/worker is created. The bridge and queue must
 * outlive every borrower. This does not grant a second concurrent queue owner. */
lie_status lie_cuda_completion_stream(lie_cuda_completion *,void **,lie_error *);
lie_status lie_cuda_completion_retire(lie_cuda_completion *,lie_cuda_completion_ticket,lie_error *);
/* IDLE/FAILED only. Always drain the borrowed stream before freeing callback
 * data, including notices from already-retired generations. Failure retains
 * resources for checked retry. No destruction/reset of the borrowed stream. */
lie_status lie_cuda_completion_close(lie_cuda_completion **,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
