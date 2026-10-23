/* SPDX-License-Identifier: MIT */
#define _POSIX_C_SOURCE 200809L
#include "lie/qwen_preparation.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifndef LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
#define LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC 0
#endif
#if LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
#include "lie/qwen_row_retention.h"
#endif

typedef enum { VACANT, READING, SELECTED, CONSUMED, DISCARDED } phase;
typedef struct {
    phase phase;
    uint64_t ticket, submitted_ns, parent;
    lie_row_stage_key key;
    lie_row_ticket row_ticket;
    int32_t history[LIE_QWEN4EXP_NGRAM_ORDER - 1], tail[LIE_QWEN4EXP_NGRAM_ORDER - 1];
    int32_t *tokens;
    size_t history_count, count, bytes;
    bool ready, timed, lookahead;
#if LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
    lie_qwen_row_retention_scope scope;
#endif
} plan;
struct lie_qwen_preparation {
    lie_qwen_preparation_options options;
    lie_qwen_preparation_info info;
    uint64_t next_sequence, next_ticket;
    uint64_t bound_ticket, bound_sequence;
    bool failed;
    lie_qwen_preparation_sequence sequences[LIE_QWEN_PREPARATION_MAX_SEQUENCES];
    plan slots[LIE_ROW_STAGE_MAX_SLOTS];
#if LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
    lie_qwen_row_retention_info retention;
#endif
};
static lie_status fail(lie_error *e, lie_status rc, const char *text) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", text);
    return rc;
}
static uint64_t now(void) {
    struct timespec t;
    if (clock_gettime(CLOCK_MONOTONIC, &t) || t.tv_sec < 0 || t.tv_nsec < 0 ||
        t.tv_nsec >= 1000000000 || (uint64_t)t.tv_sec > (UINT64_MAX - (uint64_t)t.tv_nsec) / 1000000000)
        return 0;
    return (uint64_t)t.tv_sec * 1000000000 + (uint64_t)t.tv_nsec;
}
static void add(lie_qwen_preparation *p, uint64_t *value, uint64_t n) {
    if (n > UINT64_MAX - *value) p->info.timing_valid = false;
    else *value += n;
}
static bool sequence_valid(const lie_qwen_preparation *p, const lie_qwen_preparation_sequence *s) {
    if (!p || !s || s->model != p->options.model || !s->sequence || !s->generation || !s->revision)
        return false;
    for (size_t i = 0; i < LIE_QWEN_PREPARATION_MAX_SEQUENCES; ++i) {
        const lie_qwen_preparation_sequence *v = p->sequences + i;
        if (v->sequence == s->sequence)
            return v->generation == s->generation && v->revision == s->revision;
    }
    return false;
}
static void publish_sequence(lie_qwen_preparation *p, uint64_t id,
                             const lie_qwen_preparation_sequence *s) {
    for (size_t i = 0; i < LIE_QWEN_PREPARATION_MAX_SEQUENCES; ++i)
        if (p->sequences[i].sequence == id) { p->sequences[i] = *s; return; }
}
static bool key_matches(const plan *q, const lie_qwen_preparation_sequence *s) {
    return q->key.model == s->model && q->key.sequence == s->sequence &&
           q->key.generation == s->generation && q->key.revision == s->revision;
}
static plan *by_ticket(lie_qwen_preparation *p, uint64_t ticket) {
    if (!p || !ticket) return NULL;
    for (size_t i = 0; i < LIE_ROW_STAGE_MAX_SLOTS; ++i)
        if (p->slots[i].phase != VACANT && p->slots[i].phase != DISCARDED && p->slots[i].ticket == ticket) return p->slots + i;
    return NULL;
}
static plan *by_sequence(lie_qwen_preparation *p, const lie_qwen_preparation_sequence *s) {
    for (size_t i = 0; i < LIE_ROW_STAGE_MAX_SLOTS; ++i)
        if (p->slots[i].phase != VACANT && p->slots[i].phase != DISCARDED &&
            key_matches(p->slots + i, s)) return p->slots + i;
    return NULL;
}
void lie_qwen_preparation_options_init(lie_qwen_preparation_options *o) {
    if (!o) return;
    *o = (lie_qwen_preparation_options){.abi_version = LIE_QWEN_PREPARATION_ABI,
        .struct_bytes = sizeof(*o), .max_owned_bytes = 8u * 1024u * 1024u};
    lie_qwen_ngram_options_init(&o->ngram);
}
lie_status lie_qwen_preparation_create(const lie_qwen_preparation_options *o,
                                      lie_qwen_preparation **out, lie_error *e) {
    int32_t history[LIE_QWEN4EXP_NGRAM_ORDER - 1], tail[LIE_QWEN4EXP_NGRAM_ORDER - 1];
    for (size_t i = 0; i < LIE_QWEN4EXP_NGRAM_ORDER - 1; ++i) history[i] = -1;
    if (!o || !out || *out || o->abi_version != LIE_QWEN_PREPARATION_ABI ||
        o->struct_bytes != sizeof(*o) || !o->model || !o->context || !o->vocabulary ||
        !o->max_chunk || o->max_chunk > o->context ||
        !lie_row_stage_uses_reader(o->stage, o->reader) ||
        !lie_qwen_ngram_plan(&o->ngram, history, LIE_QWEN4EXP_NGRAM_ORDER - 1,
                            NULL, 0, NULL, 0, tail, LIE_QWEN4EXP_NGRAM_ORDER - 1))
        return fail(e, LIE_INVALID, "invalid physical row preparation options");
    size_t heads = (o->ngram.order - 1) * o->ngram.heads_per_order;
    if (o->max_owned_bytes < sizeof(lie_qwen_preparation) ||
        o->max_chunk > (o->max_owned_bytes - sizeof(lie_qwen_preparation)) /
                           (sizeof(int32_t) + heads * sizeof(uint32_t)) ||
        o->max_chunk > lie_row_stage_max_rows(o->stage) / heads ||
        !lie_row_reader_admits(o->reader, (size_t)o->max_chunk * heads))
        return fail(e, LIE_UNSUPPORTED, "prefill reservation exceeds bounded row preparation");
    lie_qwen_preparation *p = calloc(1, sizeof(*p));
    if (!p) return fail(e, LIE_RESOURCE_LIMIT, "cannot allocate row preparation owner");
    p->options = *o;
    p->next_ticket = p->next_sequence = 1;
    p->info.owned_bytes = p->info.peak_owned_bytes = sizeof(*p);
    p->info.timing_valid = true;
    *out = p;
    return LIE_OK;
}
#if LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
lie_status lie_qwen_preparation_retention_configure(lie_qwen_preparation *p,
    const char *architecture, const char *mode, lie_error *e) {
    if (!p || p->retention.configured || p->next_sequence != 1 || p->next_ticket != 1 ||
        p->info.submitted)
        return fail(e, LIE_INVALID, "private retention must be configured before preparation work");
    lie_row_retention_geometry geometry;
    if (lie_row_reader_retention_geometry(p->options.reader, &geometry) != LIE_ROW_OK)
        return fail(e, LIE_BACKEND_FAILED, "private retention reader geometry unavailable");
    if (geometry.submitted)
        return fail(e, LIE_INVALID, "private retention reader already used");
    lie_qwen_row_retention_policy policy;
    lie_status rc = lie_qwen_row_retention_build(&p->options.ngram, &geometry,
        p->options.context, p->options.max_chunk, architecture, mode, &policy, e);
    if (rc == LIE_OK)
        p->retention = (lie_qwen_row_retention_info){.configured = true, .policy = policy};
    return rc;
}
lie_status lie_qwen_preparation_retention_describe(const lie_qwen_preparation *p,
    lie_qwen_row_retention_info *out) {
    if (!p || !out) return LIE_INVALID;
    *out = p->retention;
    return LIE_OK;
}
static uint32_t registered_sequences(const lie_qwen_preparation *p) {
    uint32_t n = 0;
    for (size_t i = 0; i < LIE_QWEN_PREPARATION_MAX_SEQUENCES; ++i)
        n += p->sequences[i].sequence != 0;
    return n;
}
static bool same_scope(const lie_qwen_row_retention_scope *a,
                       const lie_qwen_row_retention_scope *b) {
    const lie_qwen_row_retention_scope zero = {0};
    if (!b) b = &zero;
    return a->phase == b->phase && a->configured_width == b->configured_width &&
           a->mtp == b->mtp && a->vision == b->vision;
}
static void record_retention(lie_qwen_preparation *p, uint32_t end, bool limited) {
    if (limited) ++p->retention.limited_plans;
    else ++p->retention.native_plans;
    if (end && !(end % 2048) && end <= 262144) {
        uint32_t index = end / 2048 - 1;
        uint64_t *mask = limited ? p->retention.limited_contexts : p->retention.native_contexts;
        mask[index / 64] |= UINT64_C(1) << (index % 64);
    }
}
#endif
lie_status lie_qwen_preparation_sequence_open(lie_qwen_preparation *p,
    lie_qwen_preparation_sequence *s, lie_error *e) {
    if (!p || !s || s->sequence) return fail(e, LIE_INVALID, "invalid preparation sequence destination");
    if (p->failed) return fail(e, LIE_BACKEND_FAILED, "row preparation owner failed");
    if (p->next_sequence == UINT64_MAX) return fail(e, LIE_RESOURCE_LIMIT, "preparation sequence identity exhausted");
    size_t slot = 0;
    while (slot < LIE_QWEN_PREPARATION_MAX_SEQUENCES && p->sequences[slot].sequence) ++slot;
    if (slot == LIE_QWEN_PREPARATION_MAX_SEQUENCES)
        return fail(e, LIE_RESOURCE_LIMIT, "preparation sequence capacity exhausted");
    *s = (lie_qwen_preparation_sequence){p->options.model, p->next_sequence++, 1, 1};
    p->sequences[slot] = *s;
    return LIE_OK;
}
static lie_status io_failure(lie_qwen_preparation *p, lie_error *e) {
    p->failed = true;
    return fail(e, LIE_BACKEND_FAILED, "physical row preparation I/O or ticket failure");
}
static void observe(lie_qwen_preparation *p, plan *q, bool success) {
    if (q->timed) return;
    q->timed = true;
    uint64_t end = now();
    if (!q->submitted_ns || end < q->submitted_ns) p->info.timing_valid = false;
    else add(p, &p->info.observed_wait_ns, end - q->submitted_ns);
    if (success) add(p, &p->info.prepared_bytes, q->bytes);
}
static lie_status poll_plan(lie_qwen_preparation *p, plan *q, lie_error *e) {
    if (q->ready || q->phase == CONSUMED) return LIE_OK;
    lie_row_status rc = lie_row_stage_poll(p->options.stage, q->row_ticket, NULL);
    if (rc == LIE_ROW_PENDING) return LIE_OK;
    observe(p, q, rc == LIE_ROW_OK);
    if (rc != LIE_ROW_OK) return io_failure(p, e);
    q->ready = true;
    return LIE_OK;
}
static lie_status create_plan(lie_qwen_preparation *p,
    const lie_qwen_preparation_sequence *s, uint32_t begin, const int32_t *history,
    size_t history_count, const int32_t *tokens, size_t count, uint64_t *out, lie_error *e
#if LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
    , const lie_qwen_row_retention_scope *scope
#endif
    ) {
    if (!out || !history || history_count < p->options.ngram.order - 1 ||
        history_count >= LIE_QWEN4EXP_NGRAM_ORDER || !tokens || !count || count > p->options.max_chunk ||
        begin > p->options.context || count > p->options.context - begin || by_sequence(p, s))
        return fail(e, LIE_INVALID, "invalid preparation frontier or retained plan");
    if (p->failed) return fail(e, LIE_BACKEND_FAILED, "row preparation owner failed");
    if (s->revision == UINT64_MAX || p->next_ticket == UINT64_MAX)
        return fail(e, LIE_BACKEND_FAILED, "preparation revision/ticket exhausted");
    for (size_t i = 0; i < count; ++i)
        if (tokens[i] < 0 || (uint32_t)tokens[i] >= p->options.vocabulary)
            return fail(e, LIE_INVALID, "preparation token outside vocabulary");
    plan *q = NULL;
    for (size_t i = 0; i < LIE_ROW_STAGE_MAX_SLOTS; ++i)
        if (p->slots[i].phase == VACANT) { q = p->slots + i; break; }
    size_t heads = (p->options.ngram.order - 1) * p->options.ngram.heads_per_order;
    size_t token_bytes = count * sizeof(*tokens), row_bytes = count * heads * sizeof(uint32_t);
    if (!q || token_bytes + row_bytes > p->options.max_owned_bytes - p->info.owned_bytes)
        return fail(e, LIE_RESOURCE_LIMIT, "preparation queue full");
    uint64_t started = now();
    p->info.owned_bytes += token_bytes + row_bytes;
    if (p->info.owned_bytes > p->info.peak_owned_bytes) p->info.peak_owned_bytes = p->info.owned_bytes;
    int32_t *copy = malloc(token_bytes);
    uint32_t *rows = malloc(row_bytes);
    if (!copy || !rows) {
        free(copy); free(rows); p->info.owned_bytes -= token_bytes + row_bytes;
        return fail(e, LIE_BACKEND_FAILED, "cannot allocate admitted preparation storage");
    }
    memcpy(copy, tokens, token_bytes);
    plan next = {.phase = READING, .ticket = p->next_ticket, .submitted_ns = started,
        .key = {s->model, s->sequence, s->generation, s->revision, begin, begin + (uint32_t)count},
        .tokens = copy, .history_count = history_count, .count = count,
        .bytes = count * heads * lie_row_reader_elements(p->options.reader) * sizeof(float)};
    memcpy(next.history, history, history_count * sizeof(*history));
    bool valid = lie_qwen_ngram_plan(&p->options.ngram, next.history, history_count, copy,
        count, rows, count * heads, next.tail, LIE_QWEN4EXP_NGRAM_ORDER - 1);
#if LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
    if (scope) next.scope = *scope;
    lie_row_retention_hint hint = lie_qwen_row_retention_choose(&p->retention.policy, scope,
        begin, count, p->retention.policy.enabled ? registered_sequences(p) : 0);
    lie_row_status status = valid ? lie_row_stage_submit_retained(p->options.stage, &next.key,
        rows, count * heads, hint, &next.row_ticket) : LIE_ROW_INVALID;
#else
    lie_row_status status = valid ? lie_row_stage_submit(p->options.stage, &next.key, rows,
        count * heads, &next.row_ticket) : LIE_ROW_INVALID;
#endif
    free(rows); p->info.owned_bytes -= row_bytes;
    if (status != LIE_ROW_OK) {
        free(copy); p->info.owned_bytes -= token_bytes;
        if (status == LIE_ROW_LIMIT) {
            lie_row_stage_info state;
            if (lie_row_stage_describe(p->options.stage, &state) == LIE_ROW_OK && state.active)
                return fail(e, LIE_RESOURCE_LIMIT, "prepared row storage busy");
            /* Geometry was admitted at create. With an empty pool this is a
             * permanent allocation failure, not a capacity event to poll for. */
            return fail(e, LIE_BACKEND_FAILED, "cannot allocate admitted staged rows");
        }
        return fail(e, LIE_INVALID, "invalid physical row preparation plan");
    }
    *q = next; ++p->next_ticket; ++p->info.tickets;
    add(p, &p->info.submitted, 1);
#if LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
    record_retention(p, next.key.end, hint.row_end != 0);
#endif
    *out = q->ticket;
    return LIE_OK;
}
static bool frontier_matches(const plan *q, const lie_qwen_preparation_sequence *s,
                             uint32_t begin, const int32_t *history, size_t count) {
    return key_matches(q, s) && begin == q->key.begin && history && count == q->history_count &&
           !memcmp(q->history, history, count * sizeof(*history));
}
#if LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
static lie_status submit_scoped(lie_qwen_preparation *p,
    const lie_qwen_preparation_sequence *s, uint32_t begin, const int32_t *history,
    size_t history_count, const int32_t *tokens, size_t count, uint64_t *out, lie_error *e,
    const lie_qwen_row_retention_scope *scope)
#else
lie_status lie_qwen_preparation_submit(lie_qwen_preparation *p,
    const lie_qwen_preparation_sequence *s, uint32_t begin, const int32_t *history,
    size_t history_count, const int32_t *tokens, size_t count, uint64_t *out, lie_error *e)
#endif
{
    if (!sequence_valid(p, s) || !out)
        return fail(e, LIE_INVALID, "invalid preparation sequence or destination");
    if (p->failed) return fail(e, LIE_BACKEND_FAILED, "row preparation owner failed");
    /* A consumed parent must be released before the next demand. Otherwise
     * the caller could accumulate logical tickets outside the one-chunk bound. */
    for (size_t i = 0; i < LIE_ROW_STAGE_MAX_SLOTS; ++i) {
        plan *v = p->slots + i;
        if (v->phase != VACANT && v->phase != DISCARDED &&
            v->key.sequence == s->sequence && !v->lookahead)
            return fail(e, LIE_INVALID, "preparation demand already retained");
    }
    plan *q = by_sequence(p, s);
    if (q) {
        if (!q->lookahead || q->parent || q->phase != READING ||
            !frontier_matches(q, s, begin, history, history_count) || !tokens ||
            count != q->count || memcmp(tokens, q->tokens, count * sizeof(*tokens)))
            return fail(e, LIE_INVALID, "lookahead physical frontier/history differ");
#if LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
        if (!same_scope(&q->scope, scope))
            return fail(e, LIE_INVALID, "lookahead request scope differs");
#endif
        q->lookahead = false;
        *out = q->ticket;
        return LIE_OK;
    }
    return create_plan(p, s, begin, history, history_count, tokens, count, out, e
#if LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
        , scope
#endif
        );
}
#if LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
lie_status lie_qwen_preparation_submit(lie_qwen_preparation *p,
    const lie_qwen_preparation_sequence *s, uint32_t begin, const int32_t *history,
    size_t history_count, const int32_t *tokens, size_t count, uint64_t *out, lie_error *e) {
    return submit_scoped(p, s, begin, history, history_count, tokens, count, out, e, NULL);
}
lie_status lie_qwen_preparation_submit_scoped(lie_qwen_preparation *p,
    const lie_qwen_preparation_sequence *s, uint32_t begin, const int32_t *history,
    size_t history_count, const int32_t *tokens, size_t count,
    const lie_qwen_row_retention_scope *scope, uint64_t *out, lie_error *e) {
    if (!scope) return fail(e, LIE_INVALID, "private preparation request scope absent");
    return submit_scoped(p, s, begin, history, history_count, tokens, count, out, e, scope);
}
#endif
lie_status lie_qwen_preparation_lookahead(lie_qwen_preparation *p,
    const lie_qwen_preparation_sequence *s, uint64_t parent,
    const int32_t *prefix, size_t count, lie_error *e) {
    plan *q = by_ticket(p, parent);
    if (!sequence_valid(p, s) || !q || q->lookahead ||
        (q->phase != READING && q->phase != SELECTED) ||
        !key_matches(q, s) || !prefix || count <= q->key.end ||
        count > p->options.context || count - q->key.end > p->options.max_chunk ||
        memcmp(prefix + q->key.begin, q->tokens, q->count * sizeof(*prefix)))
        return fail(e, LIE_INVALID, "invalid lookahead parent or physical prefix");
    if (p->failed) return fail(e, LIE_BACKEND_FAILED, "row preparation owner failed");
    for (size_t i = 0; i < LIE_ROW_STAGE_MAX_SLOTS; ++i)
        if (p->slots[i].phase != VACANT && p->slots[i].phase != DISCARDED &&
            p->slots[i].lookahead && p->slots[i].key.sequence == s->sequence)
            return fail(e, LIE_INVALID, "lookahead already retained");
    lie_qwen_preparation_sequence next = *s;
    if (next.revision >= UINT64_MAX - 1)
        return fail(e, LIE_BACKEND_FAILED, "lookahead revision exhausted");
    ++next.revision;
    uint64_t ticket = 0;
    lie_status rc = create_plan(p, &next, q->key.end, q->tail, q->history_count,
        prefix + q->key.end, count - q->key.end, &ticket, e
#if LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
        , &q->scope
#endif
        );
    if (rc == LIE_OK) {
        plan *hint = by_ticket(p, ticket);
        hint->lookahead = true;
        hint->parent = parent;
    }
    return rc;
}
lie_status lie_qwen_preparation_ready(lie_qwen_preparation *p, uint64_t t, bool *ready, lie_error *e) {
    plan *q = by_ticket(p, t);
    if (!q || q->lookahead || !ready) return fail(e, LIE_INVALID, "stale preparation ticket");
    if (p->failed) return fail(e, LIE_BACKEND_FAILED, "row preparation owner failed");
    lie_status rc = poll_plan(p, q, e);
    if (rc == LIE_OK) *ready = q->ready;
    return rc;
}
static lie_status select_plan(lie_qwen_preparation *p,
    const lie_qwen_preparation_sequence *s, uint32_t begin, const int32_t *history,
    size_t count, uint64_t t, lie_row_stage_key *key, lie_row_ticket *row, bool pending, lie_error *e) {
    plan *q = by_ticket(p, t);
    if (!sequence_valid(p, s) || !q || q->lookahead || !key || !row || q->phase != READING ||
        !frontier_matches(q, s, begin, history, count))
        return fail(e, LIE_INVALID, "stale preparation frontier/history");
    if (p->failed) return fail(e, LIE_BACKEND_FAILED, "row preparation owner failed");
    for (size_t i = 0; i < LIE_ROW_STAGE_MAX_SLOTS; ++i)
        if (p->slots[i].phase == SELECTED) return fail(e, LIE_INVALID, "prepared consumer already selected");
    lie_status rc = poll_plan(p, q, e);
    if (rc != LIE_OK) return rc;
    if (!q->ready && !pending) return fail(e, LIE_INVALID, "prepared rows are not ready");
    q->phase = SELECTED; add(p, &p->info.bound, 1);
    *key = q->key; *row = q->row_ticket;
    return LIE_OK;
}
lie_status lie_qwen_preparation_select(lie_qwen_preparation *p,
    const lie_qwen_preparation_sequence *s, uint32_t begin, const int32_t *history,
    size_t count, uint64_t t, lie_row_stage_key *key, lie_row_ticket *row, lie_error *e) {
    return select_plan(p, s, begin, history, count, t, key, row, false, e);
}
lie_status lie_qwen_preparation_select_async(lie_qwen_preparation *p,
    const lie_qwen_preparation_sequence *s, uint32_t begin, const int32_t *history,
    size_t count, uint64_t t, lie_row_stage_key *key, lie_row_ticket *row, lie_error *e) {
    return select_plan(p, s, begin, history, count, t, key, row, true, e);
}
lie_status lie_qwen_preparation_mark_bound(lie_qwen_preparation *p,
    const lie_qwen_preparation_sequence *s, uint64_t t, lie_error *e) {
    plan *q = by_ticket(p, t);
    if (!sequence_valid(p, s) || !q || q->phase != SELECTED || !key_matches(q, s))
        return fail(e, LIE_INVALID, "stale preparation binding");
    p->bound_ticket = t;
    p->bound_sequence = s->sequence;
    return LIE_OK;
}
uint64_t lie_qwen_preparation_bound_ticket(const lie_qwen_preparation *p, uint64_t sequence) {
    return p && (!sequence || sequence == p->bound_sequence) ? p->bound_ticket : 0;
}
bool lie_qwen_preparation_clear_bound(lie_qwen_preparation *p, uint64_t ticket) {
    if (!p || !ticket || p->bound_ticket != ticket) return false;
    p->bound_ticket = p->bound_sequence = 0;
    return true;
}
bool lie_qwen_preparation_has_lookahead(const lie_qwen_preparation *p,
                                      const lie_qwen_preparation_sequence *s) {
    if (!sequence_valid(p, s)) return false;
    for (size_t i = 0; i < LIE_ROW_STAGE_MAX_SLOTS; ++i) {
        const plan *q = p->slots + i;
        if (q->phase == READING && q->lookahead && !q->parent && key_matches(q, s)) return true;
    }
    return false;
}
lie_status lie_qwen_preparation_match(lie_qwen_preparation *p,
    const lie_qwen_preparation_sequence *s, uint32_t begin, const int32_t *history,
    size_t history_count, const int32_t *tokens, size_t count, lie_error *e) {
    if (!sequence_valid(p, s)) return fail(e, LIE_INVALID, "invalid preparation sequence");
    if (p->failed) return fail(e, LIE_BACKEND_FAILED, "row preparation owner failed");
    plan *q = by_sequence(p, s);
    if (!q) return s->revision == UINT64_MAX ? fail(e, LIE_BACKEND_FAILED, "preparation revision exhausted") : LIE_OK;
    if (q->phase != SELECTED || !frontier_matches(q, s, begin, history, history_count) ||
        !tokens || count != q->count || memcmp(tokens, q->tokens, count * sizeof(*tokens)))
        return fail(e, LIE_INVALID, "prepared physical tokens or history differ");
    return LIE_OK;
}
lie_status lie_qwen_preparation_confirm(lie_qwen_preparation *p,
    lie_qwen_preparation_sequence *s, uint32_t end, const int32_t *history,
    size_t history_count, lie_error *e) {
    if (!sequence_valid(p, s) || s->revision == UINT64_MAX)
        return fail(e, LIE_INVALID, "invalid preparation completion identity");
    if (p->failed) return fail(e, LIE_BACKEND_FAILED, "row preparation owner failed");
    plan *q = by_sequence(p, s);
    if (q) {
        if (q->phase != SELECTED || !key_matches(q, s) || end != q->key.end || !history ||
            history_count != q->history_count || memcmp(q->tail, history, history_count * sizeof(*history)) ||
            lie_row_stage_poll(p->options.stage, q->row_ticket, NULL) != LIE_ROW_STALE)
            return io_failure(p, e);
        q->phase = CONSUMED;
        observe(p, q, true);
        add(p, &p->info.consumed, 1); add(p, &p->info.consumed_bytes, q->bytes);
    }
    ++s->revision;
    publish_sequence(p, s->sequence, s);
    return LIE_OK;
}
lie_status lie_qwen_preparation_release(lie_qwen_preparation *p, uint64_t t, lie_error *e) {
    plan *q = by_ticket(p, t);
    if (!q) return fail(e, LIE_INVALID, "stale preparation release");
    if (p->bound_ticket == t)
        return fail(e, LIE_INVALID, "bound preparation must be unbound before release");
    lie_status result = LIE_OK;
    for (size_t i = 0; i < LIE_ROW_STAGE_MAX_SLOTS; ++i) {
        plan *hint = p->slots + i;
        if (hint->phase == VACANT || hint->phase == DISCARDED || hint->parent != t) continue;
        if (q->phase == CONSUMED) hint->parent = 0;
        else if (lie_qwen_preparation_release(p, hint->ticket, e) != LIE_OK) result = LIE_BACKEND_FAILED;
    }
    lie_row_status rc = LIE_ROW_OK;
    if (q->phase != CONSUMED) {
        rc = lie_row_stage_release(p->options.stage, q->row_ticket);
        if (q->phase == SELECTED && rc == LIE_ROW_STALE) rc = LIE_ROW_OK;
        add(p, &p->info.discarded, 1); add(p, &p->info.discarded_bytes, q->bytes);
    }
    p->info.owned_bytes -= q->count * sizeof(*q->tokens);
    --p->info.tickets;
    free(q->tokens); q->tokens = NULL;
    if (rc == LIE_ROW_PENDING) q->phase = DISCARDED;
    else { observe(p, q, false); *q = (plan){0}; }
    return rc == LIE_ROW_OK || rc == LIE_ROW_PENDING ? result : io_failure(p, e);
}
lie_status lie_qwen_preparation_invalidate(lie_qwen_preparation *p,
    lie_qwen_preparation_sequence *s, bool restore, lie_error *e) {
    if (!sequence_valid(p, s)) return fail(e, LIE_INVALID, "invalid preparation invalidation");
    if (p->bound_sequence == s->sequence)
        return fail(e, LIE_INVALID, "bound preparation must be unbound before invalidation");
    lie_status result = LIE_OK;
    for (size_t i = 0; i < LIE_ROW_STAGE_MAX_SLOTS; ++i)
        if (p->slots[i].phase != VACANT && p->slots[i].phase != DISCARDED && p->slots[i].key.sequence == s->sequence) {
            lie_status rc = lie_qwen_preparation_release(p, p->slots[i].ticket, e);
            if (rc != LIE_OK) result = rc;
        }
    if (s->revision == UINT64_MAX || (restore && s->generation == UINT64_MAX)) {
        uint64_t id = s->sequence;
        *s = (lie_qwen_preparation_sequence){0};
        publish_sequence(p, id, s);
        return fail(e, LIE_BACKEND_FAILED, "preparation identity exhausted");
    }
    ++s->revision;
    if (restore) ++s->generation;
    publish_sequence(p, s->sequence, s);
    return result;
}
lie_status lie_qwen_preparation_sequence_close(lie_qwen_preparation *p,
    lie_qwen_preparation_sequence *s, lie_error *e) {
    if (!sequence_valid(p, s)) return fail(e, LIE_INVALID, "stale preparation sequence close");
    if (p->bound_sequence == s->sequence)
        return fail(e, LIE_INVALID, "bound preparation must be unbound before close");
    uint64_t id = s->sequence;
    lie_status rc = lie_qwen_preparation_invalidate(p, s, false, e);
    *s = (lie_qwen_preparation_sequence){0};
    publish_sequence(p, id, s);
    return rc;
}
lie_status lie_qwen_preparation_progress(lie_qwen_preparation *p, uint32_t *out, lie_error *e) {
    if (!p || !out) return fail(e, LIE_INVALID, "invalid preparation progress destination");
    if (lie_row_reader_drain(p->options.reader) != LIE_ROW_OK) p->failed = true;
    for (size_t i = 0; i < LIE_ROW_STAGE_MAX_SLOTS; ++i)
        if (p->slots[i].phase == READING) (void)poll_plan(p, p->slots + i, e);
    if (lie_row_stage_reap(p->options.stage, NULL) != LIE_ROW_OK) p->failed = true;
    for (size_t i = 0; i < LIE_ROW_STAGE_MAX_SLOTS; ++i) {
        plan *q = p->slots + i;
        if (q->phase == DISCARDED && !lie_row_stage_retained(p->options.stage, q->row_ticket)) {
            observe(p, q, false); *q = (plan){0};
        }
    }
    lie_row_stage_info state;
    if (lie_row_stage_describe(p->options.stage, &state) != LIE_ROW_OK) return io_failure(p, e);
    /* Logical consumed tickets still need release; draining reads no longer
     * have a logical ticket but retain their own storage. Count their union. */
    *out = state.active;
    for (size_t i = 0; i < LIE_ROW_STAGE_MAX_SLOTS; ++i)
        if (p->slots[i].phase == CONSUMED) ++*out;
    p->info.io_outstanding = state.pending;
    p->info.staged_bytes = state.owned_bytes;
    p->info.peak_staged_bytes = state.peak_owned_bytes;
    p->info.io_failures = state.io_failures;
    return p->failed ? io_failure(p, e) : LIE_OK;
}
lie_status lie_qwen_preparation_describe(lie_qwen_preparation *p, lie_qwen_preparation_info *out) {
    if (!p || !out) return LIE_INVALID;
    lie_row_stage_info state;
    if (lie_row_stage_describe(p->options.stage, &state) != LIE_ROW_OK) return LIE_BACKEND_FAILED;
    lie_row_reader_info reader;
    if (lie_row_reader_describe(p->options.reader, &reader) != LIE_ROW_OK) return LIE_BACKEND_FAILED;
    *out = p->info;
    out->io_outstanding = state.pending; out->io_failures = state.io_failures;
    out->staged_bytes = state.owned_bytes; out->peak_staged_bytes = state.peak_owned_bytes;
    out->reader_active_ns = state.reader_active_ns;
    out->owner_resume_ns = state.owner_resume_ns;
    out->timed_reads = state.timed_reads;
    out->timing_valid = out->timing_valid && state.timing_valid;
    out->reader_owned_bytes = reader.owned_bytes; out->reader_output_bytes = reader.output_bytes;
    out->read_calls = reader.read_calls; out->read_bytes = reader.read_bytes; out->cache_hits = reader.cache_hits;
    return LIE_OK;
}
void lie_qwen_preparation_destroy(lie_qwen_preparation *p) {
    if (!p) return;
    p->bound_ticket = p->bound_sequence = 0;
    for (size_t i = 0; i < LIE_ROW_STAGE_MAX_SLOTS; ++i)
        if (p->slots[i].phase != VACANT && p->slots[i].phase != DISCARDED)
            (void)lie_qwen_preparation_release(p, p->slots[i].ticket, NULL);
    free(p);
}
