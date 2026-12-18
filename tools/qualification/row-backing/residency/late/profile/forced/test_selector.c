/* SPDX-License-Identifier: MIT */
/* Compare the measured private predicate to the integrated PP-only switch. */
#include "../chunk.h"
#include <inttypes.h>
#include <stdio.h>

int main(void) {
    const uint32_t capacities[] = {4096, 4097, 262143, 262144, 262272, 262273, 262274, UINT32_MAX};
    const uint32_t widths[] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 2047, 2048, 2049, UINT32_MAX};
    uint64_t comparisons = 0;
    for (unsigned j = 0; j < sizeof capacities / sizeof *capacities; ++j) {
        uint32_t capacity = capacities[j];
        for (unsigned k = 0; k < sizeof widths / sizeof *widths; ++k) {
            uint32_t count = widths[k];
            for (unsigned mode = 0; mode < 2; ++mode) {
                for (uint32_t start = 0; start <= 262144; ++start) {
                    bool expected = count == 2048 &&
                        ((capacity == 4096 && start == 0) ||
                         (capacity == 262273 && start % 2048 == 0 &&
                          start / 2048 < (mode ? 10u : 4u)));
                    if (expected != g01_q4_profile_chunk(start, count, capacity, mode) ||
                        expected != lie_qwen_q4_prefill_chunk_selected(start, count, capacity, mode)) {
                        fprintf(stderr, "mismatch at %u %u %u %u\n", capacity, start, count, mode);
                        return 1;
                    }
                    ++comparisons;
                }
            }
        }
    }
    printf("matched %" PRIu64 " selector cases\n", comparisons);
    return 0;
}
