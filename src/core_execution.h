/* SPDX-License-Identifier: MIT */
#ifndef LIE_CORE_EXECUTION_H
#define LIE_CORE_EXECUTION_H
#include "lie/region_execution.h"
#include "lie/core.h"
typedef struct lie_core_execution lie_core_execution;
typedef struct {
    uint64_t calls_started[2],calls_finished[2],regions[2],windows[2];
    uint32_t active,cache_slots,pinned;
    uint64_t cache_bytes; /* Planned arena reservation, not RSS. */
    lie_expert_cache_info cache;
} lie_core_execution_info;
lie_status lie_core_execution_create(lie_model *,const lie_region_api *,
    const lie_region_resources *,const lie_expert_stream_options *,uint32_t width,
    uint64_t core_host_reserve,lie_core_execution **,lie_error *);
/* Startup only. Finite seed/full-layer operations use core-owned I/O; no forward.
 * changed1 requires another owner turn; ready0/changed0 waits on either FD.
 * stop cancels startup safely. No wait on a cache hit that emits no event. */
lie_status lie_core_execution_bootstrap(lie_core_execution *,uint32_t stop,uint32_t *ready,uint32_t *changed,lie_error *);
int lie_core_execution_io_fd(const lie_core_execution *);
int lie_core_execution_device_fd(const lie_core_execution *);
lie_status lie_core_execution_readiness_failed(lie_core_execution *,int,lie_error *);
lie_status lie_core_execution_progress(lie_core_execution *,lie_error *);
lie_status lie_core_execution_begin(lie_core_execution *,const lie_region_call *,uint64_t *,lie_error *);
/* One bounded state transition. completed0 never authorizes caller retirement.
 * changed1 means useful state advance; otherwise wait on actual readiness. */
lie_status lie_core_execution_step(lie_core_execution *,uint64_t,uint32_t *completed,
    uint32_t *changed,lie_region_result *,lie_error *);
lie_status lie_core_execution_cancel(lie_core_execution *,uint64_t,lie_error *);
lie_status lie_core_execution_abort(lie_core_execution *,const char *,lie_error *);
lie_status lie_core_execution_snapshot(lie_core_execution *,lie_core_execution_info *,lie_error *);
/* No outstanding call/sequence pointers on successful close. Partial create,
 * failed enqueue/drain and I/O retirement preserve the owner for retry. */
lie_status lie_core_execution_close(lie_core_execution **,lie_error *);
#endif
