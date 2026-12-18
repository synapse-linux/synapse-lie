/* SPDX-License-Identifier: MIT */
#include "chunk.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    const lie_qwen_q4_prefill_overrides all = {"1", "1", "1", "1", "1"};
    const lie_qwen_q4_prefill_overrides partial = {.mixed_tiles = "1"};
    const uint32_t caps[] = {4096, 262144, 262272, 262273, 262274, UINT32_MAX};
    const uint32_t sizes[] = {0, 1, 128, 2047, 2048, 2049, UINT32_MAX};
    for (size_t i = 0; i < sizeof(caps)/sizeof(caps[0]); ++i) {
        for (size_t j = 0; j < sizeof(sizes)/sizeof(sizes[0]); ++j) {
            uint32_t cap = caps[i], n = sizes[j];
            for (uint32_t start = 0; start <= 262144; ++start) {
                bool control = g01_q4_profile_chunk(start, n, cap, false);
                bool trial = g01_q4_profile_chunk(start, n, cap, true);
                bool added = cap == 262273 && n == 2048 && start >= 8192 &&
                             start <= 18432 && start % 2048 == 0;
                assert(control == lie_qwen_q4_prefill_qualified_chunk(start, n, cap));
                assert(trial == (control || added));
                assert((trial != control) == added);
            }
            assert(!g01_q4_profile_chunk(UINT32_MAX, n, cap, true));
        }
    }
    for (uint32_t start = 0; start < 24576; start += 2048) {
        bool a = g01_q4_profile_chunk(start, 2048, 262273, false);
        bool b = g01_q4_profile_chunk(start, 2048, 262273, true);
        unsigned mask = g01_profile_mask(lie_qwen_q4_prefill_plan_resolve(b, NULL));
        assert(mask == (start < 20480 ? 31u : 0u));
        assert(g01_profile_mask(lie_qwen_q4_prefill_plan_resolve(b, &partial)) == 4u);
        assert(g01_profile_mask(lie_qwen_q4_prefill_plan_resolve(b, &all)) == 31u);
        printf("%u %u %u\n", start + 2048,
               g01_profile_mask(lie_qwen_q4_prefill_plan_resolve(a, NULL)), mask);
    }
}
