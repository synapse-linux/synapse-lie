/* SPDX-License-Identifier: MIT */
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

enum { WAVES = 8, LANES = 32, STRIDE = 18, PLANE = 288,
       TOKENS = 128, FEATURES = 640, BLOCK_FEATURES = 128 };
static uint32_t source[WAVES * PLANE];
static uint32_t original[TOKENS * FEATURES];
static uint32_t candidate[TOKENS * FEATURES];

static uint32_t owner(unsigned j, unsigned wave, unsigned lane, unsigned element) {
    return (j << 24) | (wave << 16) | (lane << 8) | element;
}
static int destination(unsigned token, unsigned mode) {
    if (mode == 2 && token % 3 == 0)
        return -1;
    return mode == 0 ? (int)token : (int)((37 * token + 11) % TOKENS);
}
static void store(uint32_t *output, unsigned rows, unsigned block,
                  unsigned mode, unsigned token, unsigned feature,
                  unsigned address, unsigned j) {
    assert(address + 1 < WAVES * PLANE);
    assert(source[address] != UINT32_MAX && source[address + 1] != UINT32_MAX);
    assert(feature + 1 < BLOCK_FEATURES && (feature & 1) == 0);
    if (token < rows) {
        const int dst = destination(token, mode);
        if (dst >= 0) {
            const unsigned at = (unsigned)dst * FEATURES + block * BLOCK_FEATURES + feature;
            assert(at + 1 < TOKENS * FEATURES);
            assert(output[at] == UINT32_MAX && output[at + 1] == UINT32_MAX);
            output[at] = (j << 24) | source[address];
            output[at + 1] = (j << 24) | source[address + 1];
        }
    }
}
int main(void) {
    memset(source, 0xff, sizeof source);
    for (unsigned wave = 0; wave < WAVES; ++wave)
        for (unsigned lane = 0; lane < LANES; ++lane)
            for (unsigned element = 0; element < 8; ++element) {
                const unsigned address = wave * PLANE + (lane & 15) * STRIDE +
                                         2 * element + (lane >> 4);
                assert(source[address] == UINT32_MAX);
                source[address] = owner(0, wave, lane, element);
            }
    unsigned cases = 0;
    uint64_t values = 0;
    for (unsigned rows = 0; rows <= TOKENS; ++rows)
        for (unsigned block = 0; block < FEATURES / BLOCK_FEATURES; ++block)
            for (unsigned mode = 0; mode < 3; ++mode) {
                memset(original, 0xff, sizeof original);
                memset(candidate, 0xff, sizeof candidate);
                for (unsigned j = 0; j < 8; ++j)
                    for (unsigned tid = 0; tid < WAVES * LANES; ++tid)
                        for (unsigned turn = 0; turn < 4; ++turn) {
                            const unsigned flat = (turn * 256 + tid) * 2;
                            const unsigned t = j * 16 + flat / BLOCK_FEATURES;
                            const unsigned f = flat % BLOCK_FEATURES;
                            const unsigned address = (f / 16) * PLANE +
                                (flat / BLOCK_FEATURES) * STRIDE + f % 16;
                            store(original, rows, block, mode, t, f, address, j);

                            const unsigned wave = tid / LANES, lane = tid % LANES;
                            const unsigned local = (turn * LANES + lane) * 2;
                            const unsigned wave_address = wave * PLANE +
                                (local / 16) * STRIDE + local % 16;
                            assert(wave_address / PLANE == wave);
                            assert((wave_address + 1) / PLANE == wave);
                            store(candidate, rows, block, mode, j * 16 + local / 16,
                                  wave * 16 + local % 16, wave_address, j);
                        }
                assert(memcmp(original, candidate, sizeof original) == 0);
                /* The independent canonical owner formula also detects an
                 * identical mistake in the two output traversals. */
                for (unsigned t = 0; t < rows; ++t) {
                    const int dst = destination(t, mode);
                    if (dst < 0)
                        continue;
                    for (unsigned f = 0; f < BLOCK_FEATURES; ++f) {
                        const uint32_t expected = owner(t / 16, f / 16,
                            t % 16 + ((f & 1) * 16), (f % 16) / 2);
                        const unsigned at = (unsigned)dst * FEATURES +
                            block * BLOCK_FEATURES + f;
                        assert(candidate[at] == expected);
                        ++values;
                    }
                }
                unsigned at = 0;
                while (at < TOKENS * FEATURES && candidate[at] == UINT32_MAX)
                    ++at;
                if (at < TOKENS * FEATURES) {
                    candidate[at] ^= 1;
                    assert(memcmp(original, candidate, sizeof original) != 0);
                } else {
                    assert(rows == 0 || (mode == 2 && rows == 1));
                }
                ++cases;
            }
    assert(cases == 1935 && values == UINT64_C(14062720));
    printf("CPU output-ownership proof: %u cases, %llu values; no GPU numerics or speed claim\n",
           cases, (unsigned long long)values);
    return 0;
}
