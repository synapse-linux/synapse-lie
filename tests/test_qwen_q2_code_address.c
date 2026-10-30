/* SPDX-License-Identifier: MIT */
#include "lie/qwen_q2_code_address.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

static uint8_t code_for(uint32_t row, uint32_t k) {
    return (uint8_t)((row * 13 + k * 3 + (k >> 2) + (k >> 5)) & 3);
}

int main(void) {
    /* Independently encode every physical Q2 block by its two 128-element
     * halves and four bitplanes. The oracle checks logical decoded codes,
     * rather than repeating the address helper's group/offset expression. */
    static uint8_t encoded[LIE_Q2_CODE_EXPERT_BYTES];
    memset(encoded, 0x5a, sizeof(encoded));
    for (uint32_t row = 0; row < 2560; ++row)
        for (uint32_t block = 0; block < 3; ++block)
            for (uint32_t half128 = 0; half128 < 2; ++half128)
                for (uint32_t byte = 0; byte < 32; ++byte) {
                    uint8_t packed = 0;
                    for (uint32_t plane = 0; plane < 4; ++plane) {
                        const uint32_t k = block * 256 + half128 * 128 + plane * 32 + byte;
                        packed |= (uint8_t)(code_for(row, k) << (plane * 2));
                    }
                    encoded[row * 252 + block * 84 + 16 + half128 * 32 + byte] = packed;
                }
    uint32_t checked = 0, non16aligned = 0;
    for (uint32_t row = 0; row < 2560; ++row) {
        for (uint32_t group = 0; group < 20; ++group) {
            for (uint32_t half = 0; half < 2; ++half) {
                uint32_t got = UINT32_MAX;
                assert(lie_q2_code_offset_make(row, group, half, &got));
                assert(got == lie_q2_code_offset(row, group, half));
                assert(got + 16 <= LIE_Q2_CODE_EXPERT_BYTES && !(got & 3));
                for (uint32_t byte = 0; byte < 16; ++byte) {
                    const uint32_t logical_k = group * 32 + half * 16 + byte;
                    const uint8_t actual = (encoded[got + byte] >> (2 * (group % 4))) & 3;
                    assert(actual == code_for(row, logical_k));
                }
                non16aligned += (got % 16) != 0;
                ++checked;
            }
        }
    }
    assert(checked == 102400 && non16aligned > 0);
    uint32_t first;
    assert(lie_q2_code_offset_make(0,0,0,&first));
    assert((encoded[first + 1] & 3) != code_for(0,0));
    assert(((encoded[first] >> 2) & 3) != code_for(0,0));
    const uint32_t bad[][3] = {{2560,0,0},{UINT32_MAX,0,0},{0,20,0},
        {0,UINT32_MAX,0},{0,0,2},{0,0,UINT32_MAX}};
    for (unsigned i = 0; i < sizeof(bad) / sizeof(bad[0]); ++i) {
        uint32_t out = 0x936512ab;
        assert(!lie_q2_code_offset_make(bad[i][0], bad[i][1], bad[i][2], &out));
        assert(out == 0x936512ab);
    }
    assert(!lie_q2_code_offset_make(0,0,0,NULL));
    puts("Original Q2 code addresses: 102400 packets, every byte, bounds/alignment/refusals; CPU only");
    return 0;
}
