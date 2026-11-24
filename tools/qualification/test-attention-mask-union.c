/* SPDX-License-Identifier: MIT */
/* Integer diagnostic fixtures only: no model forward or GPU performance. */
#include "attention-mask-union.h"
#include <assert.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned checks;
static uint32_t seed = UINT32_C(0x2b673951);
static uint32_t random_bits(void) {
    seed ^= seed << 13;
    seed ^= seed >> 17;
    seed ^= seed << 5;
    return seed;
}

static uint32_t word_oracle(uint32_t bits, uint32_t word, uint32_t tail, uint32_t n) {
    uint32_t expected = 0;
    for (unsigned i = 0; i < 32; ++i) {
        uint64_t b = (uint64_t)word * 32 + i;
        if (b < n && (b >= tail || (bits & (UINT32_C(1) << i))))
            expected |= UINT32_C(1) << i;
    }
    return expected;
}

static void reject(lie_diag_attention_union_view v,
        lie_diag_attention_union_counts *counts, size_t bytes) {
    lie_diag_attention_union_plan before, out;
    memset(&before, 0xa5, sizeof(before));
    memcpy(&out, &before, sizeof(out));
    assert(!lie_diag_attention_union_plan_make(&v, counts, bytes, &out));
    assert(!memcmp(&before, &out, sizeof(out)));
    ++checks;
}

int main(void) {
    const size_t capacity = (size_t)2048 * 2050 * sizeof(uint32_t);
    uint32_t *mask = malloc(capacity);
    lie_diag_attention_union_counts *counts = malloc(512 * sizeof(*counts));
    assert(mask && counts);
    const lie_diag_attention_union_view valid = {mask, capacity, 2048, 260096, 2050};
    lie_diag_attention_union_plan p;
    assert(lie_diag_attention_union_plan_make(&valid, counts, 512 * sizeof(*counts), &p));
    assert(p.rows == 2048 && p.groups == 512 && p.output_bytes == 512 * sizeof(*counts));
    assert(!lie_diag_attention_union_plan_make(NULL, counts, sizeof(*counts), &p));
    assert(!lie_diag_attention_union_plan_make(&valid, NULL, sizeof(*counts), &p));
    assert(!lie_diag_attention_union_plan_make(&valid, counts, 512 * sizeof(*counts), NULL));
    checks += 4;
    lie_diag_attention_union_view v;
#define BAD(field, value) do { v = valid; v.field = (value); reject(v, counts, 512 * sizeof(*counts)); } while (0)
    BAD(mask, NULL);
    BAD(rows, 0);
    BAD(rows, 2049);
    BAD(start_pos, 262144);
    BAD(start_pos, UINT32_MAX);
    BAD(mask_words, 0);
    BAD(mask_words, 1);
    BAD(mask_words, 2051);
    BAD(mask_bytes, capacity - 1);
    BAD(mask, (const uint32_t *)((const unsigned char *)mask + 1));
    BAD(mask, (const uint32_t *)(UINTPTR_MAX - 3u));
#undef BAD
    reject(valid, counts, 0);
    reject(valid, counts, 512 * sizeof(*counts) - 1);
    reject(valid, (lie_diag_attention_union_counts *)mask, 512 * sizeof(*counts));
    reject(valid, (lie_diag_attention_union_counts *)((unsigned char *)counts + 1), 512 * sizeof(*counts));
    reject(valid, (lie_diag_attention_union_counts *)(UINTPTR_MAX - 3u), 512 * sizeof(*counts));
    assert(!lie_diag_attention_union_plan_make(&valid, counts, 512 * sizeof(*counts),
                                              (lie_diag_attention_union_plan *)mask));
    assert(!lie_diag_attention_union_plan_make(&valid, counts, 512 * sizeof(*counts),
                                              (lie_diag_attention_union_plan *)counts));
    assert(!lie_diag_attention_union_plan_make(&valid, counts, 512 * sizeof(*counts),
                                              (lie_diag_attention_union_plan *)(void *)&valid));
    checks += 3;

    const uint32_t limits[] = {0, 1, 31, 32, 33, 63, 64, 65, 2047, 2048, 2049, 65535, 65536};
    const uint32_t words[] = {0, 1, 2, 63, 64, 2047, 2048, UINT32_MAX};
    for (size_t a = 0; a < sizeof(limits) / sizeof(*limits); ++a)
        for (size_t b = 0; b < sizeof(limits) / sizeof(*limits); ++b)
            for (size_t w = 0; w < sizeof(words) / sizeof(*words); ++w) {
                const uint32_t bits = random_bits();
                assert(lie_diag_attention_union_word(bits, words[w], limits[a], limits[b]) ==
                       word_oracle(bits, words[w], limits[a], limits[b]));
                ++checks;
            }
    for (unsigned i = 0; i < 10000; ++i) {
        uint32_t bits = random_bits(), word = random_bits() % 2051;
        uint32_t tail = random_bits() % 65537, n = random_bits() % 65537;
        assert(lie_diag_attention_union_word(bits, word, tail, n) == word_oracle(bits, word, tail, n));
        ++checks;
    }

    const uint32_t rows[] = {1, 2, 3, 4, 5, 7, 8, 9, 17, 33};
    const uint32_t contexts[] = {8192, 32768, 262144};
    for (size_t a = 0; a < sizeof(rows) / sizeof(*rows); ++a)
        for (size_t b = 0; b < sizeof(contexts) / sizeof(*contexts); ++b) {
            v = valid; v.rows = rows[a]; v.start_pos = contexts[b] - rows[a];
            for (uint32_t i = 0; i < v.rows * v.mask_words; ++i) mask[i] = random_bits();
            assert(lie_diag_attention_union_plan_make(&v, counts, 512 * sizeof(*counts), &p));
            for (uint32_t g = 0; g < p.groups; ++g)
                for (uint32_t k = 0; k < 7; ++k) {
                    lie_diag_attention_union_range r = lie_diag_attention_union_range_make(p, g, k);
                    const uint32_t width = k < 4 ? 1 : k < 6 ? 2 : 4;
                    const uint32_t first = g * 4 + (k < 4 ? k : k < 6 ? 2 * (k - 4) : 0);
                    const uint32_t live = first >= v.rows ? 0 : v.rows - first < width ? v.rows - first : width;
                    assert(r.live_rows == live);
                    if (!live) { ++checks; continue; }
                    assert(r.first_row == first);
                    assert(r.tail_block == (v.start_pos + first + 1) / 4);
                    assert(r.n_blocks == (v.start_pos + first + live + 3) / 4);
                    unsigned total = 0, expected = 0;
                    for (uint32_t w = 0; w < (r.n_blocks + 31) / 32; ++w) {
                        uint32_t bits = 0;
                        for (uint32_t q = first; q < first + live; ++q) bits |= mask[(size_t)q * v.mask_words + w];
                        total += (unsigned)__builtin_popcount(lie_diag_attention_union_word(bits, w, r.tail_block, r.n_blocks));
                    }
                    /* Independent bit-at-a-time causal oracle. */
                    for (uint32_t block = 0; block < r.n_blocks; ++block) {
                        bool have = block >= r.tail_block;
                        for (uint32_t q = first; q < first + live; ++q)
                            have |= ((mask[(size_t)q * v.mask_words + block / 32] >> (block % 32)) & 1u) != 0;
                        expected += have;
                    }
                    assert(total == expected);
                    ++checks;
                }
            lie_diag_attention_union_range invalid = lie_diag_attention_union_range_make(p, 0, UINT32_MAX);
            assert(!invalid.live_rows);
        }
    free(counts);
    free(mask);
    printf("attention-mask-union CPU integer checks: %u; GPU used: false\n", checks);
    return 0;
}
