/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include "lie/row_stage.h"
#include <errno.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#ifndef LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
#define LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC 0
#endif
#if LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
#include "lie/row_request_retention.h"
#endif

typedef enum { EMPTY, READING, READY, CLAIMED, DRAINING } stage_phase;
typedef struct {
    stage_phase phase;
    lie_row_ticket ticket;
    lie_row_stage_key key;
    uint32_t *rows;
    float *values;
    float *copy_output;
    size_t count, bytes;
    size_t copied_rows, copy_rows;
    lie_row_status status;
    int io_errno;
    uint64_t submitted_ns, ready_ns;
} stage_slot;
struct lie_row_stage {
    lie_row_stage_options options;
    lie_row_stage_info info;
    uint32_t elements;
    stage_slot slots[LIE_ROW_STAGE_MAX_SLOTS];
};
static uint64_t monotonic_ns(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) || t.tv_sec < 0 || t.tv_nsec < 0 ||
        t.tv_nsec >= 1000000000 || (uint64_t)t.tv_sec >
            (UINT64_MAX - (uint64_t)t.tv_nsec) / 1000000000)
        return 0;
    return (uint64_t)t.tv_sec * 1000000000 + (uint64_t)t.tv_nsec;
}
static void record_timing(lie_row_stage *p, const lie_row_completion *c) {
    uint64_t observed = monotonic_ns();
    if (!c->submitted_ns || !c->ready_ns || !observed ||
        c->ready_ns < c->submitted_ns || observed < c->ready_ns ||
        c->ready_ns - c->submitted_ns > UINT64_MAX - p->info.reader_active_ns ||
        observed - c->ready_ns > UINT64_MAX - p->info.owner_resume_ns ||
        p->info.timed_reads == UINT64_MAX) {
        p->info.timing_valid = false;
        return;
    }
    p->info.reader_active_ns += c->ready_ns - c->submitted_ns;
    p->info.owner_resume_ns += observed - c->ready_ns;
    ++p->info.timed_reads;
}
void lie_row_stage_options_init(lie_row_stage_options *o) {
    if (o)
        *o = (lie_row_stage_options){.abi_version = LIE_ROW_STAGE_ABI,
                                     .struct_bytes = sizeof(*o),
                                     .slots = 2,
                                     .max_bytes = 64u * 1024u * 1024u};
}
static bool same(lie_row_ticket a, lie_row_ticket b) {
    return a.instance == b.instance && a.generation == b.generation && a.slot == b.slot;
}
static bool key_valid(const lie_row_stage_key *k) {
    return k && k->model && k->sequence && k->generation && k->revision && k->end > k->begin;
}
static bool key_equal(const lie_row_stage_key *a, const lie_row_stage_key *b) {
    return a->model == b->model && a->sequence == b->sequence && a->generation == b->generation &&
           a->revision == b->revision && a->begin == b->begin && a->end == b->end;
}
static stage_slot *lookup(lie_row_stage *p, lie_row_ticket t) {
    for (unsigned i = 0; i < p->options.slots; ++i)
        if (p->slots[i].phase != EMPTY && same(p->slots[i].ticket, t))
            return p->slots + i;
    return NULL;
}
static void retire(lie_row_stage *p, stage_slot *s) {
    p->info.owned_bytes -= s->bytes;
    --p->info.active;
    if (s->phase == CLAIMED)
        --p->info.claimed;
    else if (s->phase == READY)
        --p->info.ready;
    free(s->rows);
    free(s->values);
    *s = (stage_slot){0};
}
lie_row_status lie_row_stage_create(const lie_row_stage_options *o, lie_row_stage **out) {
    if (!o || !out || o->abi_version != LIE_ROW_STAGE_ABI || o->struct_bytes != sizeof(*o) ||
        !o->reader || !o->slots || o->slots > LIE_ROW_STAGE_MAX_SLOTS ||
        o->slots >= lie_row_reader_capacity(o->reader))
        return LIE_ROW_INVALID;
    if (o->max_bytes < sizeof(lie_row_stage))
        return LIE_ROW_LIMIT;
    uint32_t elements = lie_row_reader_elements(o->reader);
    if (!elements)
        return LIE_ROW_INVALID;
    lie_row_stage *p = calloc(1, sizeof(*p));
    if (!p)
        return LIE_ROW_LIMIT;
    p->options = *o;
    p->elements = elements;
    p->info.timing_valid = true;
    p->info.owned_bytes = p->info.peak_owned_bytes = sizeof(*p);
    *out = p;
    return LIE_ROW_OK;
}
#if LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
static lie_row_status submit_retained(lie_row_stage *p, const lie_row_stage_key *key,
    const uint32_t *rows, size_t count, lie_row_ticket *out, lie_row_retention_hint hint)
#else
lie_row_status lie_row_stage_submit(lie_row_stage *p, const lie_row_stage_key *key,
                                    const uint32_t *rows, size_t count, lie_row_ticket *out)
#endif
{
    if (!p || !key_valid(key) || !rows || !count || !out || count > SIZE_MAX / sizeof(*rows) ||
        count > SIZE_MAX / sizeof(float) / p->elements)
        return LIE_ROW_INVALID;
#if LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
    if (hint.row_end || hint.minimum_unique_rows) {
        lie_row_status valid = lie_row_reader_retention_limit(p->options.reader, hint);
        if (valid != LIE_ROW_OK)
            return valid;
    }
#endif
    size_t ids = count * sizeof(*rows), values = count * p->elements * sizeof(float);
    if (ids > SIZE_MAX - values || ids + values > p->options.max_bytes - p->info.owned_bytes)
        return LIE_ROW_LIMIT;
    stage_slot *s = NULL;
    for (unsigned i = 0; i < p->options.slots; ++i) {
        if (p->slots[i].phase == EMPTY)
            s = p->slots + i;
        else if (p->slots[i].phase != DRAINING && key_equal(key, &p->slots[i].key))
            return LIE_ROW_INVALID; /* One immutable plan per exact key. */
    }
    if (!s)
        return LIE_ROW_LIMIT;
    /* Reserve before allocating or submitting I/O. The peak is a reservation
     * bound (including refused allocation attempts), not process RSS. */
    p->info.owned_bytes += ids + values;
    if (p->info.owned_bytes > p->info.peak_owned_bytes)
        p->info.peak_owned_bytes = p->info.owned_bytes;
    uint32_t *ids_copy = malloc(ids);
    float *buffer = malloc(values);
    if (!ids_copy || !buffer) {
        free(ids_copy);
        free(buffer);
        p->info.owned_bytes -= ids + values;
        return LIE_ROW_LIMIT;
    }
    memcpy(ids_copy, rows, ids);
    lie_row_ticket ticket;
    lie_row_status status =
#if LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
        lie_row_reader_submit_retained(p->options.reader, ids_copy, count, buffer,
            count * p->elements, LIE_ROW_PREFETCH, key->sequence, hint, &ticket);
#else
        lie_row_reader_submit(p->options.reader, ids_copy, count, buffer, count * p->elements,
                              LIE_ROW_PREFETCH, key->sequence, &ticket);
#endif
    if (status != LIE_ROW_OK) {
        free(ids_copy);
        free(buffer);
        p->info.owned_bytes -= ids + values;
        return status;
    }
    *s = (stage_slot){.phase = READING,
                      .ticket = ticket,
                      .key = *key,
                      .rows = ids_copy,
                      .values = buffer,
                      .count = count,
                      .bytes = ids + values,
                      .status = LIE_ROW_PENDING};
    ++p->info.active;
    ++p->info.pending;
    ++p->info.submitted;
    *out = ticket;
    return LIE_ROW_OK;
}
#if LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
lie_row_status lie_row_stage_submit(lie_row_stage *p, const lie_row_stage_key *key,
    const uint32_t *rows, size_t count, lie_row_ticket *out) {
    return submit_retained(p, key, rows, count, out, (lie_row_retention_hint){0});
}
lie_row_status lie_row_stage_submit_retained(lie_row_stage *p, const lie_row_stage_key *key,
    const uint32_t *rows, size_t count, lie_row_retention_hint hint, lie_row_ticket *out) {
    return submit_retained(p, key, rows, count, out, hint);
}
#endif
static lie_row_status collect(lie_row_stage *p, stage_slot *s, bool wait) {
    if (s->phase != READING && s->phase != DRAINING)
        return s->status;
    lie_row_completion c;
    lie_row_status rc = wait ? lie_row_reader_wait(p->options.reader, s->ticket, &c)
                             : lie_row_reader_collect(p->options.reader, s->ticket, &c);
    if (rc != LIE_ROW_OK)
        return rc;
    record_timing(p, &c);
    --p->info.pending;
    s->status = c.status;
    s->io_errno = c.io_errno;
    s->submitted_ns = c.submitted_ns;
    s->ready_ns = c.ready_ns;
    if (c.rows != s->count || c.elements != s->count * p->elements || c.tag != s->key.sequence) {
        s->status = LIE_ROW_IO;
        s->io_errno = EPROTO;
    }
    if (s->status == LIE_ROW_IO)
        ++p->info.io_failures;
    if (s->phase != DRAINING) {
        s->phase = READY;
        ++p->info.ready;
    }
    return s->status;
}
lie_row_status lie_row_stage_poll(lie_row_stage *p, lie_row_ticket ticket, int *io_errno) {
    if (!p)
        return LIE_ROW_INVALID;
    stage_slot *s = lookup(p, ticket);
    if (!s || s->phase == DRAINING)
        return LIE_ROW_STALE;
    lie_row_status rc = collect(p, s, false);
    if (io_errno && rc != LIE_ROW_PENDING)
        *io_errno = s->io_errno;
    return rc;
}
lie_row_status lie_row_stage_claim(lie_row_stage *p, lie_row_ticket ticket,
                                   const lie_row_stage_key *key, const uint32_t *rows, size_t count,
                                   lie_row_stage_view *view) {
    if (!p || !key_valid(key) || !rows || !view)
        return LIE_ROW_INVALID;
    stage_slot *s = lookup(p, ticket);
    if (!s || s->phase == DRAINING || s->phase == CLAIMED || s->copy_output || s->copied_rows ||
        !key_equal(key, &s->key) ||
        s->count != count || memcmp(rows, s->rows, count * sizeof(*rows)))
        return LIE_ROW_STALE;
    lie_row_status rc = collect(p, s, false);
    if (rc != LIE_ROW_OK)
        return rc;
    s->phase = CLAIMED;
    --p->info.ready;
    ++p->info.claimed;
    ++p->info.consumed;
    *view = (lie_row_stage_view){s->values, s->rows, s->count, s->count * p->elements};
    return LIE_ROW_OK;
}
static lie_row_status copy_start(lie_row_stage *p, lie_row_ticket ticket,
    const lie_row_stage_key *key, const uint32_t *rows, size_t count,
    float *output, size_t elements, bool *more) {
    if (!p || !key_valid(key) || !rows || !output || !count || count > elements / p->elements)
        return LIE_ROW_INVALID;
    stage_slot *s = lookup(p, ticket);
    if (!s || (s->phase != READING && s->phase != READY) || s->copy_output ||
        !key_equal(key, &s->key))
        return LIE_ROW_STALE;
    size_t remaining = s->count - s->copied_rows;
    if (count > remaining || (!more && (s->copied_rows || count != remaining)) ||
        memcmp(rows, s->rows + s->copied_rows, count * sizeof(*rows)))
        return LIE_ROW_STALE;
    s->copy_output = output;
    s->copy_rows = count;
    if (more)
        *more = count < remaining;
    return LIE_ROW_OK;
}
lie_row_status lie_row_stage_copy_start(lie_row_stage *p, lie_row_ticket ticket,
    const lie_row_stage_key *key, const uint32_t *rows, size_t count,
    float *output, size_t elements) {
    return copy_start(p, ticket, key, rows, count, output, elements, NULL);
}
lie_row_status lie_row_stage_copy_start_next(lie_row_stage *p, lie_row_ticket ticket,
    const lie_row_stage_key *key, const uint32_t *rows, size_t count,
    float *output, size_t elements, bool *more) {
    if (!more)
        return LIE_ROW_INVALID;
    return copy_start(p, ticket, key, rows, count, output, elements, more);
}
lie_row_status lie_row_stage_copy_finish(lie_row_stage *p, lie_row_ticket ticket,
                                        bool wait, lie_row_completion *out) {
    if (!p || !out) return LIE_ROW_INVALID;
    stage_slot *s = lookup(p, ticket);
    if (!s || !s->copy_output || (s->phase != READING && s->phase != READY))
        return LIE_ROW_STALE;
    lie_row_status rc = collect(p, s, wait);
    if (rc == LIE_ROW_PENDING || s->phase != READY) return rc;
    size_t copied_elements = s->copy_rows * p->elements;
    if (rc == LIE_ROW_OK) {
        memcpy(s->copy_output, s->values + s->copied_rows * p->elements,
               copied_elements * sizeof(float));
        s->copied_rows += s->copy_rows;
    }
    *out = (lie_row_completion){.status = rc, .io_errno = s->io_errno,
        .rows = s->copy_rows, .elements = copied_elements, .tag = s->key.sequence,
        .submitted_ns = s->submitted_ns, .ready_ns = s->ready_ns};
    s->copy_output = NULL;
    s->copy_rows = 0;
    if (rc != LIE_ROW_OK) {
        retire(p, s);
    } else if (s->copied_rows == s->count) {
        ++p->info.consumed;
        retire(p, s);
    }
    return LIE_ROW_OK;
}
lie_row_status lie_row_stage_release(lie_row_stage *p, lie_row_ticket ticket) {
    if (!p)
        return LIE_ROW_INVALID;
    stage_slot *s = lookup(p, ticket);
    if (!s)
        return LIE_ROW_STALE;
    if (s->phase == DRAINING)
        return LIE_ROW_PENDING;
    s->copy_output = NULL; /* Cancellation detaches the consumer; I/O owns its own buffer. */
    if (s->phase == CLAIMED) {
        retire(p, s);
        return LIE_ROW_OK;
    }
    ++p->info.discarded;
    if (s->phase == READY) {
        retire(p, s);
        return LIE_ROW_OK;
    }
    lie_row_status rc = lie_row_reader_cancel(p->options.reader, s->ticket);
    if (rc != LIE_ROW_OK)
        return rc;
    s->phase = DRAINING;
    rc = collect(p, s, false);
    if (rc == LIE_ROW_PENDING)
        return rc;
    if (rc != LIE_ROW_OK && rc != LIE_ROW_CANCELLED && rc != LIE_ROW_IO)
        return rc;
    retire(p, s);
    return rc == LIE_ROW_IO ? rc : LIE_ROW_OK;
}
lie_row_status lie_row_stage_reap(lie_row_stage *p, int *io_errno) {
    if (!p)
        return LIE_ROW_INVALID;
    lie_row_status result = LIE_ROW_OK;
    int first = 0;
    for (unsigned i = 0; i < p->options.slots; ++i) {
        stage_slot *s = p->slots + i;
        if (s->phase != DRAINING)
            continue;
        lie_row_status rc = collect(p, s, false);
        if (rc == LIE_ROW_PENDING)
            continue;
        if (rc != LIE_ROW_OK && rc != LIE_ROW_CANCELLED && rc != LIE_ROW_IO)
            return rc;
        if (rc == LIE_ROW_IO && result == LIE_ROW_OK) {
            result = rc;
            first = s->io_errno;
        }
        retire(p, s);
    }
    if (io_errno)
        *io_errno = first;
    return result;
}
lie_row_status lie_row_stage_describe(const lie_row_stage *p, lie_row_stage_info *out) {
    if (!p || !out)
        return LIE_ROW_INVALID;
    *out = p->info;
    return LIE_ROW_OK;
}
size_t lie_row_stage_max_rows(const lie_row_stage *p) {
    return p ? (p->options.max_bytes - sizeof(*p)) /
                   (sizeof(uint32_t) + (size_t)p->elements * sizeof(float)) : 0;
}
bool lie_row_stage_uses_reader(const lie_row_stage *p, const lie_row_reader *r) {
    return p && r && p->options.reader == r;
}
bool lie_row_stage_retained(const lie_row_stage *p, lie_row_ticket t) {
    if (p) for (unsigned i = 0; i < p->options.slots; ++i)
        if (p->slots[i].phase != EMPTY && same(p->slots[i].ticket, t)) return true;
    return false;
}
lie_row_status lie_row_stage_close(lie_row_stage **owner) {
    if (!owner || !*owner)
        return LIE_ROW_OK;
    lie_row_stage *p = *owner;
    for (unsigned i = 0; i < p->options.slots; ++i) {
        stage_slot *s = p->slots + i;
        if (s->phase == EMPTY)
            continue;
        if (s->phase == READING || s->phase == DRAINING) {
            lie_row_status rc = lie_row_reader_cancel(p->options.reader, s->ticket);
            if (rc != LIE_ROW_OK)
                return rc;
            /* With the documented exclusive ticket ownership, wait is final
             * and may only report the recorded completion. Never free live I/O. */
            rc = collect(p, s, true);
            if (rc != LIE_ROW_OK && rc != LIE_ROW_CANCELLED && rc != LIE_ROW_IO)
                return rc;
        }
        retire(p, s);
    }
    free(p);
    *owner = NULL;
    return LIE_ROW_OK;
}
void lie_row_stage_destroy(lie_row_stage *p) {
    if (lie_row_stage_close(&p) != LIE_ROW_OK)
        abort();
}
