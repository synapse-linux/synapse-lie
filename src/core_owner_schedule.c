/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include "scheduler.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>

_Static_assert(LIE_CORE_JOBS == LIE_SCHEDULER_ROWS,
               "scheduler row capacity must match the core");

static void sweep_owner_slots(lie_core *w, lie_host_cpu_probe *host,
                              bool *progress, size_t *present) {
    /* Read each slot live: a concurrent admission must be visible later in
     * this sweep. Snapshotting all slots once changes mixed-arrival order and
     * decode batch grouping, even though this worker alone retires jobs. */
    for (size_t i=0;i<LIE_CORE_JOBS;++i) {
        uint64_t cpu_started=lie_host_cpu_mark(host);
        pthread_mutex_lock(&w->gate);
        bool has=w->jobs[i]!=NULL;
        pthread_mutex_unlock(&w->gate);
        lie_host_cpu_add(host,cpu_started,&host->slot_scan_ns);
        if (!has) continue;
        ++*present;
        if (!lie_core_owner_step(w,i,host)) continue;
        *progress=true;
        pthread_mutex_lock(&w->gate);
        lie_scheduler_count(&w->scheduler,&w->scheduler.info.owner_actions);
        pthread_mutex_unlock(&w->gate);
    }
    *progress=lie_core_decode_ready(w)||*progress;
}

static void reactive_owner_slots(lie_core *w, lie_host_cpu_probe *host,
                                 bool *progress, size_t *present) {
    *progress=lie_core_decode_ready(w)||*progress;
    uint32_t candidates=0,queued=0;
    unsigned oldest=LIE_CORE_JOBS;
    uint64_t oldest_id=UINT64_MAX;
    uint64_t cpu_started=lie_host_cpu_mark(host);
    pthread_mutex_lock(&w->gate);
    for (size_t i=0;i<LIE_CORE_JOBS;++i) if (w->jobs[i]) {
        ++*present;
        /* Cancellation needs no inference slot. Retire it even when all
         * active sequences wait for I/O or consumer credit. */
        if (w->jobs[i]->sequence || atomic_load(&w->jobs[i]->cancel))
            candidates|=UINT32_C(1)<<i;
        else {
            queued|=UINT32_C(1)<<i;
            if (w->jobs[i]->trace_id<oldest_id) {
                oldest_id=w->jobs[i]->trace_id;
                oldest=(unsigned)i;
            }
        }
    }
    bool retire=atomic_load(&w->stop)||w->info.state==LIE_FAILED;
    bool admit=w->info.active<w->options.max_active;
    pthread_mutex_unlock(&w->gate);
    lie_host_cpu_add(host,cpu_started,&host->slot_scan_ns);
    if (retire) { candidates|=queued; oldest=LIE_CORE_JOBS; }
    else if (admit&&oldest<LIE_CORE_JOBS) candidates|=UINT32_C(1)<<oldest;
    else oldest=LIE_CORE_JOBS;
    while (candidates) {
        /* Admission stays FIFO; rotate already active work. This prevents
         * slot reuse/cursor state from reversing C1 queues. */
        unsigned index=oldest<LIE_CORE_JOBS
            ? oldest : lie_scheduler_pick(candidates,w->scheduler.cursor);
        oldest=LIE_CORE_JOBS;
        candidates&=~(UINT32_C(1)<<index);
        if (!lie_core_owner_step(w,index,host)) continue;
        *progress=true;
        pthread_mutex_lock(&w->gate);
        lie_scheduler_count(&w->scheduler,&w->scheduler.info.owner_actions);
        w->scheduler.cursor=(index+1)%LIE_CORE_JOBS;
        pthread_mutex_unlock(&w->gate);
        break;
    }
}

void lie_core_schedule_owner_turn(lie_core *w, lie_schedule_mode mode,
                                  lie_host_cpu_probe *host, bool *progress,
                                  size_t *present) {
    if (mode==LIE_SCHEDULE_SWEEP)
        sweep_owner_slots(w,host,progress,present);
    else
        reactive_owner_slots(w,host,progress,present);
}
