/* SPDX-License-Identifier: MIT */
/* CPU coordinate/byte-selector proof only; GPU arithmetic remains unqualified. */
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>

static uint32_t perm(uint32_t a, uint32_t b, uint32_t selectors) {
    uint32_t result = 0;
    for (unsigned i = 0; i < 4; ++i) {
        unsigned select = (selectors >> (8 * i)) & 7;
        uint32_t source = select < 4 ? b : a;
        result |= ((source >> (8 * (select & 3))) & 255) << (8 * i);
    }
    return result;
}

static void palettes(void) {
    for (unsigned basis = 0; basis < 16; ++basis) {
        uint16_t p[4] = {(uint16_t)(1u << basis),
                         (uint16_t)~(1u << basis),
                         (uint16_t)(0x8000u ^ (1u << basis)),
                         (uint16_t)(0x7e01u ^ (1u << basis))};
        uint32_t x = p[0] | ((uint32_t)p[1] << 16);
        uint32_t y = p[2] | ((uint32_t)p[3] << 16);
        for (unsigned pattern = 0; pattern < 256; ++pattern) {
            uint32_t word = 0;
            for (unsigned i = 0; i < 4; ++i)
                word |= ((pattern >> (2 * i)) & 3u) << (8 * i);
            uint32_t lo = (perm(word, word, 0x01010000u) << 1) | 0x01000100u;
            uint32_t hi = (perm(word, word, 0x03030202u) << 1) | 0x01000100u;
            assert(perm(y, x, lo) ==
                   (p[pattern & 3] | ((uint32_t)p[(pattern >> 2) & 3] << 16)));
            assert(perm(y, x, hi) ==
                   (p[(pattern >> 4) & 3] | ((uint32_t)p[(pattern >> 6) & 3] << 16)));
        }
    }
}

static uint32_t label(unsigned row, unsigned k) {
    return (row * 64 + k) | ((row * 64 + k + 1) << 16);
}

static bool coordinates(unsigned mutant) {
    uint32_t own[32][8];
    for (unsigned lane = 0; lane < 32; ++lane)
        for (unsigned word = 0; word < 8; ++word)
            own[lane][word] = label(lane & 15, (lane >> 4) * 16 + 2 * word);
    for (unsigned lane = 0; lane < 32; ++lane) {
        unsigned peer_lane = lane ^ (mutant == 1 ? 1u : 16u);
        for (unsigned word = 0; word < 8; ++word) {
            uint32_t here = own[lane][word];
            uint32_t peer = own[peer_lane][mutant == 2 ? 7 - word : word];
            bool upper = (lane >> 4) != 0;
            if (mutant == 3) upper = !upper;
            uint32_t lo = upper ? peer : here;
            uint32_t hi = upper ? here : peer;
            if (lo != label(lane & 15, 2 * word) ||
                hi != label(lane & 15, 16 + 2 * word)) return false;
        }
    }
    return true;
}

int main(void) {
    palettes();
    assert(coordinates(0));
    for (unsigned mutant = 1; mutant <= 3; ++mutant)
        assert(!coordinates(mutant));
    puts("Q2 half-fragment: 4096 palette patterns, 256 lane-word owners, three wrong-map refusals; CPU proof only");
    return 0;
}
