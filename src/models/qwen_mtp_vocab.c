/* SPDX-License-Identifier: MIT */
/* Policy derived from Gufo MtpDraftVocab at a38917ab986c57f17c97b512f9ed985935f9116d.
 * Copyright (c) 2026 Gufo contributors. See third_party/gufo-NOTICE and
 * third_party/gufo-LICENSE. C17 ownership and bounded bitset: Synapse. */
#include "lie/qwen_mtp_vocab.h"
#include "lie/gguf.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct lie_qwen_mtp_vocab {
    uint32_t vocabulary, prefix, slots, window, count, specials;
    size_t scanned, last_miss, prior_miss, bytes;
    uint64_t epoch;
    uint64_t head_epoch;
    uint32_t head_count;
    bool head_subset, head_valid;
    int32_t *ids;
    uint32_t *known;
};
static lie_status fail(lie_error *e, lie_status s, const char *m) {
    if (e) snprintf(e->message, sizeof(e->message), "%s", m);
    return s;
}
static bool known(const lie_qwen_mtp_vocab *v, int32_t id) {
    return id >= 0 && (uint32_t)id < v->vocabulary &&
        ((uint32_t)id < v->prefix ||
         (v->known[(uint32_t)id / 32u] & (UINT32_C(1) << ((uint32_t)id % 32u))));
}
static void mark(lie_qwen_mtp_vocab *v, uint32_t id) {
    v->known[id / 32u] |= UINT32_C(1) << (id % 32u);
}
void lie_qwen_mtp_vocab_reset(lie_qwen_mtp_vocab *v) {
    if (!v) return;
    memset(v->known, 0, ((v->vocabulary + 31u) / 32u) * sizeof(*v->known));
    v->count = v->specials;
    for (uint32_t i = 0; i < v->specials; ++i) mark(v, (uint32_t)v->ids[i]);
    v->scanned = 0;
    v->last_miss = v->prior_miss = SIZE_MAX;
    v->head_valid = false;
    if (++v->epoch == 0) v->epoch = 1;
}
void lie_qwen_mtp_vocab_close(lie_qwen_mtp_vocab **out) {
    if (!out || !*out) return;
    free((*out)->known);
    free((*out)->ids);
    free(*out);
    *out = NULL;
}
lie_status lie_qwen_mtp_vocab_open(uint32_t vocabulary, uint32_t prefix,
    uint32_t slots, uint32_t window, size_t budget,
    lie_qwen_mtp_special_token special, void *context,
    lie_qwen_mtp_vocab **out, lie_error *e) {
    if (!out || *out || !special || !vocabulary || vocabulary > 1048576u ||
        !prefix || !slots || slots > vocabulary || !window)
        return fail(e, LIE_INVALID, "Invalid MTP draft vocabulary dimensions");
    if (prefix >= vocabulary)
        return fail(e, LIE_UNSUPPORTED, "MTP draft vocabulary needs excluded rows");
    size_t bit_bytes = ((size_t)vocabulary + 31u) / 32u * sizeof(uint32_t);
    size_t bytes = sizeof(lie_qwen_mtp_vocab) + (size_t)slots * sizeof(int32_t) + bit_bytes;
    if (bytes > budget)
        return fail(e, LIE_RESOURCE_LIMIT, "MTP draft vocabulary exceeds its host budget");
    lie_qwen_mtp_vocab *v = calloc(1, sizeof(*v));
    if (!v) return fail(e, LIE_RESOURCE_LIMIT, "Cannot allocate MTP draft vocabulary");
    v->vocabulary = vocabulary; v->prefix = prefix; v->slots = slots;
    v->window = window; v->bytes = bytes;
    v->ids = calloc(slots, sizeof(*v->ids));
    v->known = calloc(1, bit_bytes);
    if (!v->ids || !v->known) {
        lie_qwen_mtp_vocab_close(&v);
        return fail(e, LIE_RESOURCE_LIMIT, "Cannot allocate MTP draft vocabulary storage");
    }
    for (uint32_t id = prefix; id < vocabulary; ++id) {
        if (!special(context, (int32_t)id)) continue;
        if (v->specials + 1u >= slots) {
            lie_qwen_mtp_vocab_close(&v);
            return fail(e, LIE_UNSUPPORTED, "MTP special tokens leave no draft table rows");
        }
        v->ids[v->specials++] = (int32_t)id;
    }
    lie_qwen_mtp_vocab_reset(v);
    *out = v;
    return LIE_OK;
}
lie_status lie_qwen_mtp_vocab_catch_up(lie_qwen_mtp_vocab *v,
    const int32_t *tokens, size_t count, uint32_t *first_added, lie_error *e) {
    if (!v || !first_added || (count && !tokens) || count > UINT32_MAX || count < v->scanned)
        return fail(e, LIE_INVALID, "Invalid MTP draft vocabulary history range");
    for (size_t i = v->scanned; i < count; ++i)
        if (tokens[i] >= 0 && (uint32_t)tokens[i] >= v->vocabulary)
            return fail(e, LIE_INVALID, "MTP draft history token exceeds vocabulary");
    *first_added = v->count;
    for (; v->scanned < count; ++v->scanned) {
        int32_t id = tokens[v->scanned];
        if (known(v, id)) continue;
        v->prior_miss = v->last_miss;
        v->last_miss = v->scanned;
        if (id < 0 || v->count == v->slots) continue;
        mark(v, (uint32_t)id);
        v->ids[v->count++] = id;
    }
    return LIE_OK;
}
bool lie_qwen_mtp_vocab_quiet(const lie_qwen_mtp_vocab *v) {
    return v && (v->prior_miss == SIZE_MAX ||
        (v->scanned > v->prior_miss && v->scanned - v->prior_miss > v->window));
}
bool lie_qwen_mtp_vocab_fits(const lie_qwen_mtp_vocab *v, int32_t anchor) {
    return v && known(v, anchor) && lie_qwen_mtp_vocab_quiet(v);
}
void lie_qwen_mtp_vocab_pending_head_clear(lie_qwen_mtp_vocab *v) {
    if (v) v->head_valid = false;
}
void lie_qwen_mtp_vocab_pending_head_mark(lie_qwen_mtp_vocab *v, bool subset) {
    if (!v) return;
    v->head_epoch = v->epoch;
    v->head_count = v->count;
    v->head_subset = subset;
    v->head_valid = true;
}
bool lie_qwen_mtp_vocab_pending_head_matches(const lie_qwen_mtp_vocab *v, bool subset) {
    return v && v->head_valid && v->head_epoch == v->epoch &&
        v->head_count == v->count && v->head_subset == subset;
}
const int32_t *lie_qwen_mtp_vocab_ids(const lie_qwen_mtp_vocab *v) { return v ? v->ids : NULL; }
uint32_t lie_qwen_mtp_vocab_count(const lie_qwen_mtp_vocab *v) { return v ? v->count : 0; }
uint32_t lie_qwen_mtp_vocab_specials(const lie_qwen_mtp_vocab *v) { return v ? v->specials : 0; }
uint32_t lie_qwen_mtp_vocab_prefix(const lie_qwen_mtp_vocab *v) { return v ? v->prefix : 0; }
size_t lie_qwen_mtp_vocab_scanned(const lie_qwen_mtp_vocab *v) { return v ? v->scanned : 0; }
size_t lie_qwen_mtp_vocab_owned_bytes(const lie_qwen_mtp_vocab *v) { return v ? v->bytes : 0; }
uint64_t lie_qwen_mtp_vocab_epoch(const lie_qwen_mtp_vocab *v) { return v ? v->epoch : 0; }
bool lie_qwen_mtp_vocab_device_plan(uint32_t type, uint32_t columns,
    uint32_t slots, lie_qwen_mtp_vocab_device *out) {
    if (!out || type != LIE_GGUF_Q8_0 || !columns || columns % 32u ||
        !slots || slots > LIE_QWEN_MTP_DRAFT_TABLE) return false;
    uint64_t row = (uint64_t)columns / 32u * 34u;
    if (row > SIZE_MAX / slots || row + sizeof(int32_t) > SIZE_MAX / slots)
        return false;
    *out = (lie_qwen_mtp_vocab_device){(size_t)row,
        ((size_t)row + sizeof(int32_t)) * slots};
    return true;
}
