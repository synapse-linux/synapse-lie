/* SPDX-License-Identifier: MIT */
/* CPU encoded-address/plane oracle only; no model forward or GPU evidence. */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <stdint.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    uint64_t checks = 0;
    for (unsigned seed = 0; seed < 256; ++seed) {
        /* Include physical K768 padding and distinct row owners. */
        uint8_t rows[128][252];
        for (unsigned r = 0; r < 128; ++r)
            for (unsigned b = 0; b < 252; ++b)
                rows[r][b] = (uint8_t)(seed + 17 * r + 29 * b);
        for (unsigned tid = 0; tid < 256; ++tid) {
            const unsigned row = tid / 2, half = tid % 2;
            uint8_t cache[32];
            memset(cache, 0xa5, sizeof cache);
            unsigned loaded = 0;
            for (unsigned stage = 0; stage < 20; stage += 2) {
                const unsigned group = stage + half;
                const unsigned base = (group / 8) * 84 + 16 + ((group % 8) / 4) * 32;
                const unsigned shift = 2 * (group % 4);
                assert(base + 32 <= 252);
                if ((stage & 3) == 0) {
                    memcpy(cache, rows[row] + base, sizeof cache);
                    loaded += sizeof cache;
                }
                for (unsigned b = 0; b < 32; ++b) {
                    assert(cache[b] == rows[row][base + b]);
                    const unsigned code = (cache[b] >> shift) & 3;
                    /* Independent original Q2_K per-element address formula. */
                    const unsigned k = group * 32 + b;
                    const unsigned local = k % 256;
                    const unsigned address = (k / 256) * 84 + 16 +
                                             (local / 128) * 32 + local % 32;
                    const unsigned original =
                        (rows[row][address] >> (2 * ((local % 128) / 32))) & 3;
                    assert(code == original);
                    ++checks;
                }
            }
            assert(loaded == 160); /* Native is320 per fetch lane. */
        }
    }
    printf("Q2 raw-code temporal address/plane checks=%llu; CPU only\n",
           (unsigned long long)checks);
    return 0;
}
