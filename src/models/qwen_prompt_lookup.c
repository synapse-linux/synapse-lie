/* SPDX-License-Identifier: MIT */
/* PromptLookup matching policy from Gufo a38917ab986c57f17c97b512f9ed985935f9116d.
 * Copyright (c) 2026 Gufo contributors; see third_party/gufo-NOTICE and
 * third_party/gufo-LICENSE.
 * Synapse C17 ownership: one admitted context-bound allocation and checked
 * spans/state. Key packing, newest-first chains, longest-match/tie order,
 * request boundary and accepted-copy resume policy preserve the MIT source. */
#include "lie/qwen_prompt_lookup.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define KEY_TOKENS 3u
#define RESUME_MIN_MATCH 5u
#define RESUME_WINDOW 512u
#define RESUME_BACK 8u
#define NONE UINT32_MAX
#define EMPTY UINT64_MAX

struct lie_qwen_prompt_lookup {
    uint64_t *keys;
    uint32_t *values, *previous;
    size_t bytes;
    uint32_t capacity, slots, shift, entries, indexed;
    int32_t last;
    lie_qwen_prompt_lookup_state state;
};
_Static_assert(sizeof(lie_qwen_prompt_lookup_state) == 8, "Lookup state is two u32 fields");
_Static_assert(sizeof(lie_qwen_prompt_lookup) % _Alignof(uint64_t) == 0,
    "Inline lookup keys retain their natural alignment");

static lie_status fail(lie_error *e, lie_status s, const char *message) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", message);
    return s;
}
static uint32_t slots_for(uint32_t capacity) {
    uint32_t slots = 1024;
    while (slots < 2u * capacity) slots *= 2u;
    return slots;
}
bool lie_qwen_prompt_lookup_plan(uint32_t capacity, size_t *bytes) {
    if (!bytes || !capacity || capacity > LIE_QWEN_LOOKUP_MAX_TOKENS) return false;
    uint64_t size = sizeof(lie_qwen_prompt_lookup) +
        (uint64_t)slots_for(capacity) * (sizeof(uint64_t) + sizeof(uint32_t)) +
        (uint64_t)capacity * sizeof(uint32_t);
    if (size > SIZE_MAX) return false;
    *bytes = (size_t)size;
    return true;
}
static void clear_index(lie_qwen_prompt_lookup *p) {
    if (p->entries) memset(p->keys, 0xff, (size_t)p->slots * sizeof(*p->keys));
    p->entries = p->indexed = 0;
    p->state.resume = NONE;
}
void lie_qwen_prompt_lookup_clear(lie_qwen_prompt_lookup *p) {
    if (!p) return;
    clear_index(p);
    p->state.request_start = NONE;
}
void lie_qwen_prompt_lookup_begin_request(lie_qwen_prompt_lookup *p) {
    if (p) p->state = (lie_qwen_prompt_lookup_state){NONE, NONE};
}
lie_status lie_qwen_prompt_lookup_open(uint32_t capacity, size_t budget,
    lie_qwen_prompt_lookup **out, lie_error *e) {
    size_t bytes = 0;
    if (!out || *out || !lie_qwen_prompt_lookup_plan(capacity, &bytes))
        return fail(e, LIE_INVALID, "Invalid prompt lookup capacity or destination");
    if (bytes > budget)
        return fail(e, LIE_RESOURCE_LIMIT, "Prompt lookup exceeds its host budget");
    lie_qwen_prompt_lookup *p = calloc(1, bytes);
    if (!p) return fail(e, LIE_RESOURCE_LIMIT, "Cannot allocate prompt lookup index");
    p->bytes = bytes; p->capacity = capacity; p->slots = slots_for(capacity);
    p->shift = 64;
    for (uint32_t n = p->slots; n > 1; n >>= 1) --p->shift;
    p->keys = (uint64_t *)(p + 1);
    p->values = (uint32_t *)(p->keys + p->slots);
    p->previous = p->values + p->slots;
    memset(p->keys, 0xff, (size_t)p->slots * sizeof(*p->keys));
    lie_qwen_prompt_lookup_clear(p);
    *out = p;
    return LIE_OK;
}
void lie_qwen_prompt_lookup_close(lie_qwen_prompt_lookup **out) {
    if (out && *out) { free(*out); *out = NULL; }
}
size_t lie_qwen_prompt_lookup_owned_bytes(const lie_qwen_prompt_lookup *p) {
    return p ? p->bytes : 0;
}
uint32_t lie_qwen_prompt_lookup_capacity(const lie_qwen_prompt_lookup *p) {
    return p ? p->capacity : 0;
}
uint32_t lie_qwen_prompt_lookup_indexed(const lie_qwen_prompt_lookup *p) {
    return p ? p->indexed : 0;
}
lie_status lie_qwen_prompt_lookup_step(lie_qwen_prompt_lookup *p, uint32_t position,
    bool *eligible, lie_error *e) {
    if (!p || !eligible || position > p->capacity)
        return fail(e, LIE_INVALID, "Invalid prompt lookup step");
    *eligible = p->state.request_start != NONE;
    if (!*eligible) p->state.request_start = position;
    return LIE_OK;
}
bool lie_qwen_prompt_lookup_state_valid(lie_qwen_prompt_lookup_state s, uint32_t tokens) {
    return (s.resume == NONE || s.resume <= tokens) &&
        (s.request_start == NONE || s.request_start <= tokens);
}
lie_status lie_qwen_prompt_lookup_save(const lie_qwen_prompt_lookup *p,
    lie_qwen_prompt_lookup_state *out, lie_error *e) {
    if (!p || !out) return fail(e, LIE_INVALID, "Invalid prompt lookup state destination");
    *out = p->state;
    return LIE_OK;
}
lie_status lie_qwen_prompt_lookup_restore(lie_qwen_prompt_lookup *p,
    lie_qwen_prompt_lookup_state state, uint32_t tokens, lie_error *e) {
    if (!p || tokens > p->capacity || !lie_qwen_prompt_lookup_state_valid(state, tokens))
        return fail(e, LIE_INVALID, "Invalid prompt lookup restore state");
    lie_qwen_prompt_lookup_clear(p);
    p->state = state;
    return LIE_OK;
}
lie_status lie_qwen_prompt_lookup_observe(lie_qwen_prompt_lookup *p, uint32_t start,
    uint32_t proposed, uint32_t accepted, lie_error *e) {
    if (!p || start > p->capacity || proposed > p->capacity - start || accepted > proposed)
        return fail(e, LIE_INVALID, "Invalid verified prompt copy range");
    p->state.resume = 2u * accepted < proposed ? NONE : start + accepted;
    return LIE_OK;
}
static bool token_span(const int32_t *tokens, size_t count) {
    if (count && !tokens) return false;
    for (size_t i = 0; i < count; ++i)
        if (tokens[i] < 0 || (uint32_t)tokens[i] > UINT32_C(0x1fffff)) return false;
    return true;
}
static uint64_t key(const int32_t *tokens) {
    uint64_t k = 0;
    for (uint32_t i = 0; i < KEY_TOKENS; ++i) k = (k << 21) | (uint32_t)tokens[i];
    return k;
}
static uint32_t slot(const lie_qwen_prompt_lookup *p, uint64_t k) {
    return (uint32_t)((k * UINT64_C(0x9E3779B97F4A7C15)) >> p->shift);
}
static uint32_t exchange(lie_qwen_prompt_lookup *p, uint64_t k, uint32_t end) {
    uint32_t i = slot(p, k);
    while (p->keys[i] != EMPTY && p->keys[i] != k) i = (i + 1u) & (p->slots - 1u);
    uint32_t previous = p->keys[i] == EMPTY ? NONE : p->values[i];
    if (p->keys[i] == EMPTY) ++p->entries;
    p->keys[i] = k; p->values[i] = end;
    return previous;
}
static uint32_t head(const lie_qwen_prompt_lookup *p, uint64_t k) {
    if (!p->entries) return NONE;
    for (uint32_t i = slot(p, k);; i = (i + 1u) & (p->slots - 1u)) {
        if (p->keys[i] == k) return p->values[i];
        if (p->keys[i] == EMPTY) return NONE;
    }
}
lie_status lie_qwen_prompt_lookup_extend(lie_qwen_prompt_lookup *p,
    const int32_t *committed, size_t count, bool prompt_only, lie_error *e) {
    if (!p || count > p->capacity || (count && !committed))
        return fail(e, LIE_INVALID, "Invalid committed prompt lookup tokens");
    if (prompt_only && p->state.request_start != NONE && count > p->state.request_start)
        count = p->state.request_start;
    const bool rebuild = count < p->indexed ||
        (p->indexed && committed[p->indexed - 1u] != p->last);
    const uint32_t first = rebuild ? 0 : p->indexed;
    /* Validate only newly indexed IDs. Re-scanning all committed history on
     * every decode would turn the incremental index into O(context*output). */
    if (!token_span(count ? committed + first : NULL, count - first))
        return fail(e, LIE_INVALID, "Invalid new prompt lookup token IDs");
    if (rebuild) clear_index(p);
    for (uint32_t end = p->indexed; end < count; ++end)
        p->previous[end] = end < KEY_TOKENS ? NONE : exchange(p, key(committed + end - KEY_TOKENS), end);
    p->indexed = (uint32_t)count;
    if (p->indexed) p->last = committed[p->indexed - 1u];
    return LIE_OK;
}
static int32_t at(const int32_t *committed, size_t count, const int32_t *tail, size_t index) {
    return index < count ? committed[index] : tail[index - count];
}
lie_status lie_qwen_prompt_lookup_find(const lie_qwen_prompt_lookup *p,
    const int32_t *committed, size_t count, const int32_t *tail, size_t tail_count,
    uint32_t minimum, lie_qwen_prompt_lookup_match *out, lie_error *e) {
    if (!p || !out || count < p->indexed || count > p->capacity ||
        tail_count > p->capacity - count || (count && !committed) || (tail_count && !tail))
        return fail(e, LIE_INVALID, "Invalid prompt lookup query range");
    const size_t context = count + tail_count;
    size_t available = context;
    if (p->state.request_start != NONE)
        available = context > p->state.request_start ? context - p->state.request_start : 0;
    size_t maximum = available < LIE_QWEN_LOOKUP_MAX_MATCH ? available : LIE_QWEN_LOOKUP_MAX_MATCH;
    lie_qwen_prompt_lookup_match best = {0};
    if (maximum < KEY_TOKENS) { *out = best; return LIE_OK; }
    for (size_t i = context - maximum; i < context; ++i) {
        int32_t t = at(committed, count, tail, i);
        if (t < 0 || (uint32_t)t > UINT32_C(0x1fffff))
            return fail(e, LIE_INVALID, "Invalid prompt lookup query token ID");
    }
    int32_t triple[KEY_TOKENS];
    for (uint32_t i = 0; i < KEY_TOKENS; ++i) triple[i] = at(committed, count, tail, context - KEY_TOKENS + i);
    uint32_t end = head(p, key(triple));
    for (uint32_t n = 0; n < LIE_QWEN_LOOKUP_MAX_CANDIDATES && end != NONE; ++n) {
        uint32_t length = KEY_TOKENS;
        while (length < maximum && end > length &&
            committed[end - length - 1u] == at(committed, count, tail, context - length - 1u)) ++length;
        bool resumes = p->state.resume != NONE &&
            end + RESUME_BACK >= p->state.resume && end <= p->state.resume + RESUME_WINDOW;
        if (end < p->indexed && length > best.length &&
            (length >= minimum || (resumes && length >= RESUME_MIN_MATCH)))
            best = (lie_qwen_prompt_lookup_match){end, length};
        end = p->previous[end];
    }
    *out = best;
    return LIE_OK;
}
lie_status lie_qwen_prompt_lookup_copy_plan(const lie_qwen_prompt_lookup *p,
    const int32_t *committed, size_t count, const int32_t *chain, size_t chain_count,
    uint32_t cap, uint32_t minimum_copies, bool sampled, bool stop_at_eos,
    lie_qwen_prompt_lookup_stop is_stop, void *context,
    lie_qwen_prompt_copy_plan *out, lie_error *e) {
    if (!p || !out || !chain || !chain_count || chain_count > 8 || cap > 8 ||
        count > p->capacity || cap > p->capacity - count ||
        (count && !committed) || (stop_at_eos && !is_stop))
        return fail(e, LIE_INVALID, "Invalid prompt copy plan binding");
    lie_qwen_prompt_copy_plan plan = {.width = (uint32_t)chain_count};
    if (chain_count >= cap) { *out = plan; return LIE_OK; }
    bool stop = false;
    lie_status status = LIE_OK;
    if (stop_at_eos) {
        status = is_stop(context, chain[chain_count - 1], &stop, e);
        if (status != LIE_OK) return status;
        if (stop) { *out = plan; return LIE_OK; }
    }
    lie_qwen_prompt_lookup_match match;
    status = lie_qwen_prompt_lookup_find(p, committed, count, chain, chain_count,
        sampled ? LIE_QWEN_LOOKUP_SAMPLED_MIN_MATCH : LIE_QWEN_LOOKUP_MIN_MATCH,
        &match, e);
    if (status != LIE_OK) return status;
    if (!match.length) { *out = plan; return LIE_OK; }
    uint32_t available = cap - (uint32_t)chain_count;
    if (available > p->indexed - match.start) available = p->indexed - match.start;
    if (available < minimum_copies) { *out = plan; return LIE_OK; }
    plan.source_start = match.start;
    for (; plan.copied < available;) {
        int32_t token = committed[match.start + plan.copied];
        ++plan.copied;
        if (stop_at_eos) {
            status = is_stop(context, token, &stop, e);
            if (status != LIE_OK) return status;
            if (stop) { plan.includes_stop = true; break; }
        }
    }
    plan.width += plan.copied;
    *out = plan;
    return LIE_OK;
}
lie_status lie_qwen_prompt_lookup_observation(uint32_t chain, uint32_t keep,
    uint32_t copied, bool stopped, lie_qwen_prompt_copy_observation *out, lie_error *e) {
    if (!out || !chain || !keep || keep > chain || copied >= chain)
        return fail(e, LIE_INVALID, "Invalid verified prompt copy counts");
    uint32_t neural = chain - 1u - copied;
    uint32_t accepted = keep - 1u < neural ? keep - 1u : neural;
    bool all = accepted == neural;
    uint32_t observed = all ? keep - 1u : accepted;
    *out = (lie_qwen_prompt_copy_observation){neural, accepted,
        keep - 1u - accepted, observed, stopped || all ? observed : neural};
    return LIE_OK;
}
