/* SPDX-License-Identifier: MIT */
#include "worker_internal.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct lie_core_checkpoint {
    atomic_uint refs;
    uint64_t payload_bytes;
    char origin[33]; /* Core's immutable, unique lifetime namespace. */
    uint32_t count, context, chunk, capacity;
    unsigned char scope[32];
    int32_t *tokens;
    lie_state *state;
};

void lie_core_checkpoint_retain(lie_core_checkpoint *p) {
    if (p) atomic_fetch_add(&p->refs, 1);
}
void lie_core_checkpoint_release(lie_core_checkpoint **out) {
    if (!out || !*out) return;
    lie_core_checkpoint *p = *out;
    *out = NULL;
    if (atomic_fetch_sub(&p->refs, 1) != 1) return;
    lie_state_destroy(&p->state);
    free(p->tokens);
    free(p);
}
uint32_t lie_core_checkpoint_tokens(const lie_core_checkpoint *p) {
    return p ? p->count : 0;
}
uint64_t lie_core_checkpoint_payload_bytes(const lie_core_checkpoint *p) {
    return p ? p->payload_bytes : 0;
}
lie_status lie_job_prompt_checkpoint(lie_job *j, lie_core_checkpoint **out,
                                      lie_error *error) {
    if (!j || !out || *out) return LIE_INVALID;
    pthread_mutex_lock(&j->gate);
    bool ok = j->info.retired && j->prompt_checkpoint &&
        (j->info.finish == LIE_FINISH_LENGTH || j->info.finish == LIE_FINISH_STOP);
    if (ok) {
        *out = j->prompt_checkpoint;
        lie_core_checkpoint_retain(*out);
    }
    pthread_mutex_unlock(&j->gate);
    if (!ok && error)
        snprintf(error->message, sizeof(error->message), "prompt checkpoint unavailable");
    return ok ? LIE_OK : LIE_INVALID;
}

static void phase_begin(lie_core *w, lie_job *j, lie_executor_phase phase) {
    pthread_mutex_lock(&w->gate);
    if (w->dispatch) abort();
    w->dispatch = j;
    j->executing = true;
    w->info.executor_phase = phase;
    pthread_mutex_unlock(&w->gate);
}
static void phase_end(lie_core *w, lie_job *j, uint64_t start, bool valid,
                      bool restore) {
    uint64_t end = 0;
    valid = lie_worker_clock_ns(&end) && valid && end >= start;
    pthread_mutex_lock(&j->gate);
    if (!valid) j->info.timing_valid = false;
    else if (restore) j->info.checkpoint_restore_ns += end - start;
    else j->info.checkpoint_capture_ns += end - start;
    pthread_mutex_unlock(&j->gate);
    pthread_mutex_lock(&w->gate);
    w->dispatch = NULL;
    j->executing = false;
    w->info.executor_phase = LIE_EXECUTOR_IDLE;
    pthread_mutex_unlock(&w->gate);
}
void lie_core_checkpoint_prefill_begin(lie_job *j) {
    if (!lie_worker_clock_ns(&j->checkpoint_prefill_started)) {
        pthread_mutex_lock(&j->gate);
        j->info.timing_valid=false;
        pthread_mutex_unlock(&j->gate);
    }
}

/* Owner only, after complete prompt preparation and before normal cache lookup.
 * A foreign or divergent handle is an error, never an inferred cache miss. */
lie_status lie_core_checkpoint_begin(lie_core *w, lie_job *j, lie_error *error) {
    if (j->checkpoint_started) return LIE_OK;
    j->checkpoint_started = true;
    j->cache_checked = j->ssd_checked = true;
    lie_core_checkpoint *p = j->resume_checkpoint;
    if (!p) { lie_core_checkpoint_prefill_begin(j); return LIE_OK; }
    if (memcmp(p->origin,w->output_namespace,sizeof(p->origin)) || p->context != w->options.context ||
        p->chunk != j->prefill.chunk_tokens || p->capacity != j->prefill.capacity_tokens ||
        p->count > j->tokens || memcmp(p->scope, j->cache_scope, sizeof(p->scope)) ||
        memcmp(p->tokens, j->prompt, (size_t)p->count * sizeof(*p->tokens))) {
        snprintf(error->message, sizeof(error->message), "incompatible prompt checkpoint");
        return LIE_INVALID;
    }
    if (!p->state) {
        j->replay_until = p->count;
        return LIE_OK;
    }
    phase_begin(w, j, LIE_EXECUTOR_RESTORE);
    uint64_t start = 0;
    bool valid = lie_worker_clock_ns(&start);
    lie_status rc = lie_state_restore(j->sequence, p->state, error);
    phase_end(w, j, start, valid, true);
    if (rc != LIE_OK) return rc;
    j->fed = j->position = p->count;
    pthread_mutex_lock(&j->gate);
    j->info.cached_tokens = p->count;
    pthread_mutex_unlock(&j->gate);
    pthread_mutex_lock(&w->gate);
    lie_throughput_cache(&w->throughput, p->count);
    pthread_mutex_unlock(&w->gate);
    lie_core_checkpoint_release(&j->resume_checkpoint);
    lie_core_checkpoint_prefill_begin(j);
    return LIE_OK;
}

/* Capture only the pre-decode frontier, irrespective of the serving cache's
 * min-token/alignment/eviction policies. An oversized/unsupported payload keeps
 * exact IDs for replay. A transfer failure remains fatal; never retry as replay.
 * The byte limit covers payload; bounded descriptor/ID ownership is additional. */
lie_status lie_core_checkpoint_capture(lie_core *w, lie_job *j, lie_error *error) {
    if (!j->explicit_checkpoint || j->prompt_checkpoint_checked || j->fed != j->tokens)
        return LIE_OK;
    j->prompt_checkpoint_checked = true;
    uint64_t end=0;
    bool valid=lie_worker_clock_ns(&end);
    pthread_mutex_lock(&j->gate);
    if (!valid || !j->checkpoint_prefill_started || end<j->checkpoint_prefill_started)
        j->info.timing_valid=false;
    else j->info.checkpoint_prefill_ns=end-j->checkpoint_prefill_started;
    pthread_mutex_unlock(&j->gate);
    lie_core_checkpoint *p = j->prompt_checkpoint;
    if (!p) goto decode_ready; /* Last point: no subsequent restore. */
    memcpy(p->tokens, j->prompt, j->tokens * sizeof(*j->prompt));
    memcpy(p->origin,w->output_namespace,sizeof(p->origin));
    p->context = w->options.context;
    p->chunk = j->prefill.chunk_tokens;
    p->capacity = j->prefill.capacity_tokens;
    p->count = (uint32_t)j->tokens;
    memcpy(p->scope, j->cache_scope, sizeof(p->scope));
    if (!j->checkpoint_limit || !lie_backend_prefix_state_supported()) goto decode_ready;
    phase_begin(w, j, LIE_EXECUTOR_CAPTURE);
    uint64_t start = 0, bytes = 0, payload = 0;
    valid = lie_worker_clock_ns(&start);
    lie_state_layout layout;
    lie_status rc = lie_state_plan(j->sequence, &layout, &bytes, error);
    if (rc == LIE_UNSUPPORTED) {
        rc = LIE_OK;
        if (error) *error = (lie_error){0};
    } else if (rc == LIE_OK) {
        if (!lie_state_validate(&layout, &payload)) rc = LIE_INVALID;
        else if (payload && payload <= j->checkpoint_limit) {
            rc = lie_state_capture(j->sequence, &layout, bytes, &p->state, error);
            if (rc == LIE_OK) p->payload_bytes = payload;
        }
    }
    phase_end(w, j, start, valid, false);
    pthread_mutex_lock(&j->gate);
    j->info.checkpoint_payload_bytes = p->payload_bytes;
    pthread_mutex_unlock(&j->gate);
    if (rc!=LIE_OK) return rc;
decode_ready:
    if (!lie_worker_clock_ns(&j->checkpoint_decode_started)) {
        pthread_mutex_lock(&j->gate);j->info.timing_valid=false;pthread_mutex_unlock(&j->gate);
    }
    return LIE_OK;
}

bool lie_core_checkpoint_admit(lie_core *w, lie_job *j,
                               const lie_core_checkpoint_options *o) {
    if (!j->request.token_count || j->request.token_count >= w->options.context)
        return false;
    j->explicit_checkpoint = true;
    j->checkpoint_limit = o->max_payload_bytes;
    if (o->capture_prompt) {
        lie_core_checkpoint *p = calloc(1, sizeof(*p));
        if (!p) return false;
        atomic_init(&p->refs, 1);
        p->tokens = malloc(j->request.token_count * sizeof(*p->tokens));
        if (!p->tokens) { free(p); return false; }
        j->prompt_checkpoint = p;
    }
    j->resume_checkpoint = o->resume;
    lie_core_checkpoint_retain(j->resume_checkpoint);
    return true;
}
