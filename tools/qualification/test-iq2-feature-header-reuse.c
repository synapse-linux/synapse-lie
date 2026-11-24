/* SPDX-License-Identifier: MIT */
/* Integer transport/pipeline proof only, not GPU numerics or performance. */
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { K = 2560, STAGES = K / 64, BLOCKS = K / 256 };

/* Tagged headers distinguish both tensors and all blocks; paired lanes share. */
static uint16_t header(uint32_t bits, unsigned tensor, unsigned block) {
    uint32_t x = bits + 1103u * tensor + 8191u * block;
    x ^= x >> 11;
    return (uint16_t)x;
}

static unsigned exercise(uint32_t bits, unsigned mode, unsigned *loads) {
    uint16_t cached[2][2] = {{0}};
    unsigned mismatch = 0;
    for (unsigned stage = 0; stage < STAGES; ++stage) {
        unsigned kb = 2 * stage;
        for (unsigned tensor = 0; tensor < 2; ++tensor) {
            for (unsigned lane = 0; lane < 2; ++lane) {
                /* Original addresses use k32/8, not the refresh predicate. */
                unsigned block = (kb + lane) / 8;
                assert(block < BLOCKS);
                uint16_t original = header(bits, tensor, block);
                bool refresh = mode == 0 ? (kb & 7u) == 0
                             : mode == 1 ? kb == 0
                             : mode == 2 ? (kb & 15u) == 0
                                         : ((kb + 2) & 7u) == 0;
                if (refresh) { cached[tensor][lane] = original; ++*loads; }
                /* commit() consumes the current header before next fetch. */
                uint16_t published;
                memcpy(&published, &cached[tensor][lane], sizeof(published));
                mismatch += published != original;
            }
        }
    }
    return mismatch;
}

int main(void) {
    uint64_t compared = 0;
    unsigned loads = 0;
    for (uint32_t bits = 0; bits <= UINT16_MAX; ++bits) {
        unsigned count = 0;
        assert(exercise(bits, 0, &count) == 0);
        assert(count == 2 * 2 * BLOCKS);
        compared += 2 * 2 * STAGES;
        loads += count;
    }
    for (unsigned bad = 1; bad <= 3; ++bad) {
        unsigned ignored = 0;
        assert(exercise(0x7e01u, bad, &ignored) != 0);
    }
    assert(loads == 65536u * 2 * 2 * BLOCKS);
    printf("{\"passed\":true,\"GPU_used\":false,\"raw_half_patterns\":65536,"
           "\"pipeline_compares\":%llu,\"refresh_mutants_rejected\":3}\n",
           (unsigned long long)compared);
    return 0;
}
