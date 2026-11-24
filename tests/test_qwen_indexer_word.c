/* SPDX-License-Identifier: MIT */
/* Synthetic integer publication tests; no model scoring or GPU execution. */
#include "lie/qwen_indexer_word.h"
#include <assert.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t word_cases, row_cases, score_values;

static uint32_t reference_word(uint32_t above, uint32_t tied, uint32_t keep) {
    uint32_t result = above;
    for (unsigned i = 0; i < 32; ++i) {
        const uint32_t bit = UINT32_C(1) << i;
        if ((tied & bit) && keep) {
            result |= bit;
            --keep;
        }
    }
    return result;
}

static void check_word(uint32_t above, uint32_t tied, uint32_t keep) {
    assert(lie_qwen_indexer_word_select(above, tied, keep) ==
           reference_word(above, tied, keep));
    ++word_cases;
}

struct rank_entry { uint32_t value, index; };

static int rank_order(const void *left, const void *right) {
    const struct rank_entry *a = left, *b = right;
    if (a->value != b->value) return a->value > b->value ? -1 : 1;
    return a->index < b->index ? -1 : a->index != b->index;
}

static void row_case(uint32_t complete, uint32_t budget, unsigned pattern) {
    assert(budget > 0 && complete <= 65536u);
    const uint32_t live_words = (complete + 31u) / 32u;
    const uint32_t words = live_words + 2u;
    uint32_t *expected = calloc(words, sizeof *expected);
    uint32_t *guarded = malloc((words + 4u) * sizeof *guarded);
    uint32_t *values = malloc((complete ? complete : 1u) * sizeof *values);
    struct rank_entry *rank = malloc((complete ? complete : 1u) * sizeof *rank);
    assert(expected && guarded && values && rank);
    for (uint32_t i = 0; i < words + 4u; ++i) guarded[i] = UINT32_C(0xdeadbeef);
    uint32_t *actual = guarded + 2;
    for (uint32_t i = 0; i < complete; ++i) {
        uint32_t value = 0;
        if (pattern == 1) value = UINT32_C(0x3f000000) + (i * 104729u) % 16777216u;
        if (pattern == 2) value = UINT32_C(0x3f800000) + i % 7u;
        if (pattern == 3) {
            const uint32_t special[] = {0, 1, UINT32_C(0x007fffff), UINT32_C(0x00800000),
                UINT32_C(0x3f7fffff), UINT32_C(0x3f800000), UINT32_C(0x3f800001), UINT32_C(0x7f7fffff)};
            value = special[(i * 17u + i / 31u) % 8u];
        }
        values[i] = value;
        rank[i] = (struct rank_entry){value, i};
    }
    if (complete <= budget) {
        for (uint32_t i = 0; i < words; ++i) expected[i] = actual[i] = UINT32_MAX;
    } else {
        /* Independent complete-row rank: descending exact bits, lowest index
         * for ties. Only the threshold input is shared with publication. */
        qsort(rank, complete, sizeof *rank, rank_order);
        for (uint32_t i = 0; i < budget; ++i)
            expected[rank[i].index / 32u] |= UINT32_C(1) << (rank[i].index % 32u);
        const uint32_t threshold = rank[budget - 1u].value;
        uint32_t above_count = 0;
        for (uint32_t i = 0; i < complete; ++i) above_count += values[i] > threshold;
        assert(above_count < budget);
        const uint32_t remaining = budget - above_count;
        uint32_t ties_before = 0;
        for (uint32_t word = 0; word < live_words; ++word) {
            uint32_t above = 0, tied = 0, ties_here = 0;
            for (uint32_t lane = 0; lane < 32u; ++lane) {
                const uint32_t index = word * 32u + lane;
                if (index >= complete) continue;
                const uint32_t bit = UINT32_C(1) << lane;
                if (values[index] > threshold) above |= bit;
                if (values[index] == threshold) { tied |= bit; ++ties_here; }
            }
            actual[word] = lie_qwen_indexer_word_select(above, tied,
                remaining > ties_before ? remaining - ties_before : 0u);
            ties_before += ties_here;
        }
        for (uint32_t word = live_words; word < words; ++word) actual[word] = 0;
    }
    assert(memcmp(actual, expected, words * sizeof *actual) == 0);
    for (unsigned i = 0; i < 2; ++i) {
        assert(guarded[i] == UINT32_C(0xdeadbeef));
        assert(guarded[words + 2u + i] == UINT32_C(0xdeadbeef));
    }
    ++row_cases;
    score_values += complete;
    free(rank); free(values); free(guarded); free(expected);
}

int main(void) {
    const uint32_t keeps[] = {0, 1, 2, 7, 15, 16, 17, 31, 32, 33, UINT32_MAX};
    for (uint32_t low = 0; low <= UINT16_MAX; ++low) {
        for (size_t k = 0; k < sizeof keeps / sizeof *keeps; ++k) {
            check_word((~low) & UINT32_C(0xa5a5a5a5), low, keeps[k]);
            const uint32_t high = low << 16;
            check_word((~high) & UINT32_C(0x5a5a5a5a), high, keeps[k]);
        }
    }
    uint32_t seed = UINT32_C(0x83b1e72d);
    for (uint32_t i = 0; i < 65536u; ++i) {
        seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5;
        for (size_t k = 0; k < sizeof keeps / sizeof *keeps; ++k)
            check_word((~seed) & UINT32_C(0x92492492), seed, keeps[k]);
    }
    const uint32_t lengths[] = {0, 1, 31, 32, 33, 255, 256, 257, 511, 512, 513,
                               4095, 4096, 4097, 65535, 65536};
    const uint32_t budgets[] = {1, 7, 31, 32, 33, 511, 512, 1024};
    for (size_t n = 0; n < sizeof lengths / sizeof *lengths; ++n)
        for (size_t k = 0; k < sizeof budgets / sizeof *budgets; ++k)
            for (unsigned pattern = 0; pattern < 4; ++pattern)
                row_case(lengths[n], budgets[k], pattern);
    /* Deliberately wrong publications must disagree with the independent
     * oracle: highest ties, one extra tie and dropped above-threshold bits. */
    assert(reference_word(0, UINT32_C(0x80000001), 1) != UINT32_C(0x80000000));
    assert(lie_qwen_indexer_word_select(0, 3, 2) != reference_word(0, 3, 1));
    assert(lie_qwen_indexer_word_select(0, 2, 1) != reference_word(1, 2, 1));
    printf("{\"passed\":true,\"word_cases\":%" PRIu64 ",\"row_cases\":%" PRIu64
           ",\"synthetic_score_values\":%" PRIu64 ",\"mutation_controls\":3,"
           "\"GPU_used\":false,\"model_scoring\":false,\"GPU_threshold_qualification\":false}\n",
           word_cases, row_cases, score_values);
    return 0;
}
