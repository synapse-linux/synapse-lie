/* SPDX-License-Identifier: MIT */
/* Private prospective C17 resource policy. No numerical model forward. */
#include "lie/qwen_row_retention.h"
#include <stdio.h>
#include <string.h>

#ifndef LIE_QWEN_ROW_RETENTION_CAPACITY128K
#define LIE_QWEN_ROW_RETENTION_CAPACITY128K 0
#endif

#if defined(LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC) && LIE_ROW_REQUEST_RETENTION_DIAGNOSTIC
static bool profile(const lie_qwen_ngram_options *o, uint64_t rows, uint64_t *cut) {
    /* Original GGUF metadata retained in R209/R270. Unknown layouts preserve
     * native publication. Validate actual contiguous offsets and padded tail. */
    static const uint32_t sizes[16] = {20000003,20000023,20000033,20000047,
        20000059,20000063,20000069,20000077,20000081,20000093,20000107,20000147,
        20000153,20000159,20000161,20000171};
    static const uint64_t multipliers[3] = {UINT64_C(23703573157769),
        UINT64_C(20109073645365), UINT64_C(8052911324071)};
    if (o->abi_version != LIE_QWEN4EXP_NGRAM_OPTIONS_ABI || o->struct_bytes != sizeof(*o) ||
        o->order != 3 || o->heads_per_order != 8 || o->eos_token != 248044)
        return false;
    for (size_t i = 0; i < 3; ++i)
        if (o->multipliers[i] != multipliers[i]) return false;
    uint64_t end = 0;
    for (size_t i = 0; i < 16; ++i) {
        if (o->vocab[i] != sizes[i] || o->offsets[i] != end) return false;
        end += o->vocab[i];
    }
    if (((end + 127) & ~UINT64_C(127)) != rows) return false;
    *cut = o->offsets[o->heads_per_order];
    return *cut && *cut < end;
}
lie_status lie_qwen_row_retention_build(const lie_qwen_ngram_options *o,
    const lie_row_retention_geometry *g, uint32_t context, uint32_t max_chunk,
    const char *architecture, const char *mode, lie_qwen_row_retention_policy *out, lie_error *e) {
    if (!o || !g || !out || (mode && strcmp(mode, "0") && strcmp(mode, "1"))) {
        if (e) snprintf(e->message, sizeof(e->message), "invalid private row-retention options");
        return LIE_INVALID;
    }
    uint64_t cut = 0;
    /* Prospective automatic profile, not a product default. Admission at cold
     * creation keeps larger capacities native for their entire history. The
     * legacy 256K diagnostic remains available in its original build profile.
     * No request/header/benchmark identity participates in this decision. */
#if LIE_QWEN_ROW_RETENTION_CAPACITY128K
    const uint32_t admitted_context = 131201;
    const bool automatic = true;
#else
    const uint32_t admitted_context = 262273;
    const bool automatic = false;
#endif
    bool supported = architecture && !strncmp(architecture, "gfx1151", 7) &&
        (architecture[7] == '\0' || architecture[7] == ':') &&
        context == admitted_context && max_chunk == 2048 &&
        g->encoding == LIE_WEIGHT_ENCODING_BF16 && g->elements == 160 &&
        g->io == LIE_ROW_BUFFERED && !g->direct && !g->configured_readers && g->readers == 32 &&
        g->requests == 3 && g->cache_slots == 16384 && g->cache_payload_bytes == (size_t)5 * 1024 * 1024 &&
        g->requested_cache_bytes == (size_t)8 * 1024 * 1024 &&
        g->max_owned_bytes == (size_t)64 * 1024 * 1024 && g->max_rows >= 32768 &&
        profile(o, g->rows, &cut);
    *out = (lie_qwen_row_retention_policy){.supported = supported,
        .enabled = supported && ((automatic && !mode) || (mode && !strcmp(mode, "1"))), .chunk = 2048,
        .min_end = 10240, .max_end = 131072, .row_end = supported ? cut : 0,
        .minimum_unique_rows = 1024};
    return LIE_OK;
}
lie_row_retention_hint lie_qwen_row_retention_choose(const lie_qwen_row_retention_policy *p,
    const lie_qwen_row_retention_scope *scope, uint32_t begin, size_t count,
    uint32_t registered_sequences) {
    if (!p || !p->supported || !p->enabled || !scope ||
        scope->phase != LIE_QWEN_ROW_PHASE_PREFILL || scope->configured_width != 1 ||
        scope->mtp || scope->vision || registered_sequences != 1 || count != p->chunk ||
        count > UINT32_MAX - begin || begin + count < p->min_end || begin + count > p->max_end)
        return (lie_row_retention_hint){0};
    return (lie_row_retention_hint){p->row_end, p->minimum_unique_rows};
}
#endif
