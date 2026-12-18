/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include "scheduler.h"
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>

_Static_assert(LIE_CORE_JOBS == LIE_SCHEDULER_ROWS,
               "scheduler row capacity must match the core");

bool lie_core_schedule_prefill(lie_core *w, lie_job *j) {
    if (w->prompt.owner == j)
        return true;
    /* Cache handling has already validated and applied the state. Looking
     * only at cache configuration or a prefix lookup would exempt misses. */
    const bool reused = j->info.cached_tokens && !j->replay_until;
    if (reused && !j->schedule_reuse_recorded) {
        j->schedule_reuse_recorded = true;
        pthread_mutex_lock(&w->gate);
        lie_worker_trace_job_locked(w,j,LIE_TRACE_PREFILL_REUSED,LIE_OK,
            j->position,j->info.cached_tokens,0,true);
        pthread_mutex_unlock(&w->gate);
    }
    if (j->fed == j->tokens)
        return true;
    if (w->prompt.owner || (!reused && w->execution_decode.ticket))
        return false;
    w->prompt.owner = j;
    w->prompt.cold = !reused;
    if (reused)
        return true;
    pthread_mutex_lock(&w->gate);
    lie_worker_trace_job_locked(w,j,LIE_TRACE_COLD_PREFILL_ACQUIRED,LIE_OK,
        j->position,0,0,true);
    pthread_mutex_unlock(&w->gate);
    return true;
}

void lie_core_schedule_release_prefill_locked(lie_core *w, lie_job *j, lie_status status) {
    if (w->prompt.owner != j)
        return;
    w->prompt.owner = NULL;
    if (!w->prompt.cold)
        return;
    w->prompt.cold = false;
    w->cold_decode_due = true;
    lie_worker_trace_job_locked(w,j,LIE_TRACE_COLD_PREFILL_RELEASED,status,
        j->position,0,0,true);
}

static unsigned oldest_candidate(const lie_core *w, uint32_t mask) {
    unsigned oldest = LIE_CORE_JOBS;
    for (unsigned index = 0; index < LIE_CORE_JOBS; ++index)
        if ((mask & (UINT32_C(1) << index)) &&
            (oldest == LIE_CORE_JOBS ||
             w->jobs[index]->trace_id < w->jobs[oldest]->trace_id))
            oldest = index;
    return oldest;
}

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
                                 bool exclusive, bool *progress, size_t *present) {
    bool decode_first = !exclusive || w->execution_decode.ticket ||
                         (w->cold_decode_due && !w->prompt.cold);
    if (decode_first) {
        w->cold_decode_due = false;
        *progress=lie_core_decode_ready(w)||*progress;
    }
    uint32_t candidates=0,queued=0;
    unsigned oldest=LIE_CORE_JOBS;
    unsigned prompt_slot=LIE_CORE_JOBS;
    uint64_t oldest_id=UINT64_MAX;
    uint64_t cpu_started=lie_host_cpu_mark(host);
    pthread_mutex_lock(&w->gate);
    for (size_t i=0;i<LIE_CORE_JOBS;++i) if (w->jobs[i]) {
        ++*present;
        lie_job *job = w->jobs[i];
        if (job == w->prompt.owner)
            prompt_slot = (unsigned)i;
        /* Cancellation needs no inference slot. Retire it even when all
         * active sequences wait for I/O or consumer credit. */
        if (job->sequence || atomic_load(&job->cancel))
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
    if (exclusive && !retire && w->prompt.cold && prompt_slot < LIE_CORE_JOBS) {
        /* During a cold wait, only drain provider work and cancellations.
         * During a suffix wait, let peers restore and decode full hits.
         * schedule_prefill still holds back all other prompt chunks. */
        for (unsigned i=0;i<LIE_CORE_JOBS;++i) {
            uint32_t bit = UINT32_C(1) << i;
            if (!(candidates & bit) || i == prompt_slot)
                continue;
            lie_job *job = w->jobs[i];
            if (!atomic_load(&job->cancel) && !job->execution_ticket)
                candidates &= ~bit;
        }
    }
    while (candidates) {
        /* Admission stays FIFO; rotate already active work. This prevents
         * slot reuse/cursor state from reversing C1 queues. */
        unsigned index = exclusive
            ? (prompt_slot < LIE_CORE_JOBS ? prompt_slot : oldest_candidate(w, candidates))
            : (oldest < LIE_CORE_JOBS ? oldest
                                     : lie_scheduler_pick(candidates,w->scheduler.cursor));
        prompt_slot=LIE_CORE_JOBS;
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
    if (exclusive && !decode_first && !w->prompt.cold && !w->cold_decode_due)
        *progress=lie_core_decode_ready(w)||*progress;
}

void lie_core_schedule_owner_turn(lie_core *w, lie_schedule_mode mode,
                                  lie_host_cpu_probe *host, bool *progress,
                                  size_t *present) {
    if (mode==LIE_SCHEDULE_SWEEP)
        sweep_owner_slots(w,host,progress,present);
    else
        reactive_owner_slots(w,host,mode==LIE_SCHEDULE_COLD_EXCLUSIVE,progress,present);
}
