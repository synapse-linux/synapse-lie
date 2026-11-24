/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q8_GENERIC_CU_ARCHIVE_H
#define LIE_QUALIFY_Q8_GENERIC_CU_ARCHIVE_H
/* Qualification-only, bounded full-array reader. No device API or model data.
 * The public reader fixes all shapes/counts; untrusted headers never allocate. */
#include "q8-encoded-fixture.h"
#include <stdlib.h>

enum { LIE_Q8_CU_GUARD = 16, LIE_Q8_CU_RECORDS = 594 };
static const uint32_t lie_q8_cu_shapes[9][2] = {
    {2560,6144},{2560,640},{2560,2560},{10240,2560},{512,2560},{128,2560},
    {13,96},{1,32},{17,544}
};
typedef struct {
    uint64_t id, kind, m, k, stride, pattern, bank, reference, wb, xb, count, reserved;
} lie_q8_cu_record;
typedef struct { size_t records, numerical_pairs, fp64_rows, timed_pairs; } lie_q8_cu_archive_result;
typedef bool (*lie_q8_cu_take)(void *, void *, size_t);

static inline bool lie_q8_cu_expected(unsigned id, lie_q8_cu_record *r,
    unsigned *change) {
    if (!r || !change || id >= LIE_Q8_CU_RECORDS) return false;
    *r = (lie_q8_cu_record){0}; r->id = id; *change = 0;
    unsigned shape, step;
    if (id < 72) {
        shape = id / 8; step = id % 8;
        if (step < 5) r->pattern = step;
        else { r->kind = 1; *change = step - 4; }
    } else {
        shape = (id - 72) / 87; step = (id - 72) % 87;
        if (step < 3) { r->kind = 2; r->bank = step + 1; }
        else {
            r->kind = step < 45 ? 3 : 4; r->bank = (step - 3) % 3 + 1;
            r->reference = 72 + shape * 87 + r->bank - 1;
        }
    }
    r->m = lie_q8_cu_shapes[shape][0]; r->k = lie_q8_cu_shapes[shape][1];
    r->stride = ((r->k + 511) / 512) * 16; r->count = r->m + 32;
    if (r->kind < 3) {
        r->wb = (r->m * (r->k / 32) + 32) * 34;
        r->xb = (r->stride + 32) * 36;
    }
    return true;
}
static inline uint64_t lie_q8_cu_u64(const unsigned char *p) {
    uint64_t v = 0;
    for (unsigned i = 0; i < 8; ++i) v |= (uint64_t)p[i] << (8 * i);
    return v;
}
static inline bool lie_q8_cu_header(const unsigned char raw[96], unsigned id,
    lie_q8_cu_record *out, unsigned *change) {
    lie_q8_cu_record r;
    if (!lie_q8_cu_expected(id, &r, change)) return false;
    const uint64_t fields[] = {r.id,r.kind,r.m,r.k,r.stride,r.pattern,r.bank,
        r.reference,r.wb,r.xb,r.count,r.reserved};
    for (unsigned i = 0; i < 12; ++i)
        if (lie_q8_cu_u64(raw + i * 8) != fields[i]) return false;
    *out = r; return true;
}
static inline bool lie_q8_cu_outputs(const lie_q8_cu_record *r, const float *a,
    const float *b) {
    if (!r || r->count != r->m + 32 ||
        !lie_q8_reference_parent_bits(a, (size_t)r->count, b, (size_t)r->count)) return false;
    for (size_t i = 0; i < r->count; ++i)
        if ((i < 16 || i >= 16 + r->m) && a[i] != -83.125f) return false;
    return true;
}
static inline bool lie_q8_cu_archive(lie_q8_cu_take take, void *context,
    lie_q8_cu_archive_result *result, const char **error) {
    /* Largest admitted cell, not a size read from the archive. */
    const size_t max_w = (10240u * 80u + 32u) * 34u, max_x = (192u + 32u) * 36u;
    const size_t max_o = (10240u + 32u) * sizeof(float);
    unsigned char *w = NULL, *x = NULL, *ew = NULL, *ex = NULL;
    float *a = NULL, *b = NULL, *previous = NULL, *refs[18] = {0};
    bool passed = false; const char *why = "Allocation failed";
    if (!take || !result || !error) return false;
    *result = (lie_q8_cu_archive_result){0};
    w = malloc(max_w); ew = malloc(max_w); x = malloc(max_x); ex = malloc(max_x);
    a = malloc(max_o); b = malloc(max_o); previous = malloc(max_o);
    if (!w || !ew || !x || !ex || !a || !b || !previous) goto done;
    unsigned char magic[8];
    why = "Invalid or short archive magic";
    if (!take(context, magic, sizeof magic) || memcmp(magic, "LIEQ8G01", 8)) goto done;
    for (unsigned id = 0; id < LIE_Q8_CU_RECORDS; ++id) {
        unsigned char raw[96]; lie_q8_cu_record r; unsigned change;
        why = "Missing, reordered or invalid record header";
        if (!take(context, raw, sizeof raw) || !lie_q8_cu_header(raw, id, &r, &change)) goto done;
        why = "Short complete operand or output array";
        if (!take(context, w, (size_t)r.wb) || !take(context, x, (size_t)r.xb) ||
            !take(context, a, (size_t)r.count * 4) || !take(context, b, (size_t)r.count * 4)) goto done;
        why = "Nonfinite, unequal or guard-corrupted full output";
        if (!lie_q8_cu_outputs(&r, a, b)) goto done;
        if (r.kind < 3) {
            lie_q8_reference_view v = {ew + 16 * 34, ex + 16 * 36,
                (size_t)r.wb - 32 * 34, (size_t)r.xb - 32 * 36,
                (uint32_t)r.k, (uint32_t)r.m, (uint32_t)r.stride};
            memset(ew, 0x5a, (size_t)r.wb); memset(ex, 0xa7, (size_t)r.xb);
            why = "Encoded operand, guard, padding or fixture mutation differs";
            if (!lie_q8_reference_fixture_variant(&v, (unsigned)r.pattern, change, (unsigned)r.bank) ||
                memcmp(w, ew, (size_t)r.wb) || memcmp(x, ex, (size_t)r.xb)) goto done;
            lie_q8_reference_result checked;
            why = "Full-row encoded FP64 witness failed";
            if (lie_q8_reference_check(&v, b + 16, (size_t)r.m, 1e-5, 1e-9, &checked) !=
                LIE_Q8_REFERENCE_PASS || checked.rows_checked != r.m) goto done;
            result->fp64_rows += checked.rows_checked; ++result->numerical_pairs;
            if (r.kind == 1) {
                why = "Graph replay did not change the full output";
                if (!memcmp(previous, a, (size_t)r.count * 4)) goto done;
            }
            if ((r.kind == 0 && r.pattern == 0) || r.kind == 1)
                memcpy(previous, a, (size_t)r.count * 4);
            if (r.kind == 2) {
                size_t slot = (id - 72) / 87 * 3 + (size_t)r.bank - 1;
                refs[slot] = malloc((size_t)r.count * 4);
                why = "Reference allocation failed";
                if (!refs[slot]) goto done;
                memcpy(refs[slot], a, (size_t)r.count * 4);
            }
        } else {
            size_t slot = (id - 72) / 87 * 3 + (size_t)r.bank - 1;
            why = "Timed complete output differs from its bank reference";
            if (!refs[slot] || memcmp(refs[slot], a, (size_t)r.count * 4)) goto done;
            ++result->timed_pairs;
        }
        ++result->records;
    }
    why = "Incomplete archive coverage";
    passed = result->records == 594 && result->numerical_pairs == 90 &&
        result->fp64_rows == 204408 && result->timed_pairs == 504;
done:
    for (unsigned i = 0; i < 18; ++i) free(refs[i]);
    free(previous); free(b); free(a); free(ex); free(ew); free(x); free(w);
    *error = passed ? NULL : why; return passed;
}
#endif
