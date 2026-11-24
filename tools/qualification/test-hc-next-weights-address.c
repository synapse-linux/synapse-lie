/* SPDX-License-Identifier: MIT */
#include "hc-next-weights-address.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    unsigned char touched[LIE_HNW_BYTES / 16u] = {0};
    uint32_t source[LIE_HNW_BYTES / 4u];
    uint32_t state = 1, packets = 0, empty = 0;
    /* All IEEE encodings are ordinary opaque uint32 payloads here. This is
     * exact transport/index coverage, not a CPU model/numerical forward. */
    for (uint32_t k = 0; k < LIE_HNW_BYTES / 4u; ++k) {
        state = state * UINT32_C(1664525) + UINT32_C(1013904223);
        source[k] = state;
    }
    const uint32_t special[] = {0, UINT32_C(0x80000000), UINT32_C(0x7f800000),
        UINT32_C(0xff800000), UINT32_C(0x7fc00001), UINT32_C(0x7f800001),
        1, UINT32_C(0x007fffff), UINT32_C(0x00800000), UINT32_C(0x7f7fffff)};
    memcpy(source, special, sizeof(special));
    for (uint32_t o = 0; o < 4; ++o)
        for (uint32_t s = 0; s < 4; ++s)
            for (uint32_t part = 0; part < 3; ++part)
                for (uint32_t tid = 0; tid < 256; ++tid) {
                    const uint32_t i = 4u * (part * 256u + tid);
                    uint32_t offset = UINT32_MAX;
                    if (i >= 2560) {
                        assert(!lie_hnw_offset_make(o, s, i, &offset));
                        assert(offset == UINT32_MAX); ++empty;
                        continue;
                    }
                    assert(lie_hnw_offset_make(o, s, i, &offset));
                    const uint64_t original = ((uint64_t)o * 10240u + (uint64_t)s * 2560u + i) * 4u;
                    assert(offset == original && offset % 16u == 0 && offset <= LIE_HNW_BYTES - 16u);
                    assert(touched[offset / 16u]++ == 0);
                    uint32_t delivered[4], expected[4];
                    memcpy(delivered, (const unsigned char *)source + offset, 16);
                    memcpy(expected, source + o * 10240u + s * 2560u + i, 16);
                    assert(memcmp(delivered, expected, 16) == 0); ++packets;
                }
    for (uint32_t i = 0; i < sizeof(touched); ++i) assert(touched[i] == 1);
    uint32_t out = UINT32_C(0xaabbccdd);
    unsigned refused = 0;
    const uint32_t invalid[][3] = {{4,0,0},{0,4,0},{UINT32_MAX,0,0},{0,UINT32_MAX,0},
        {0,0,1},{0,0,2},{0,0,3},{0,0,2559},{0,0,2560},{0,0,UINT32_MAX}};
    for (size_t n = 0; n < sizeof(invalid) / sizeof(invalid[0]); ++n) {
        assert(!lie_hnw_offset_make(invalid[n][0], invalid[n][1], invalid[n][2], &out));
        assert(out == UINT32_C(0xaabbccdd)); ++refused;
    }
    assert(!lie_hnw_offset_make(0,0,0,NULL)); ++refused;
    _Alignas(uint32_t) unsigned char bad[8] = {0};
    for (unsigned n = 1; n < 4; ++n) {
        assert(!lie_hnw_offset_make(0,0,0,(uint32_t *)(void *)(bad+n))); ++refused;
    }
    assert(packets == 10240 && empty == 2048 && refused == 14);
    printf("{\"passed\":true,\"packets\":%u,\"covered_F32_bytes\":%u,\"empty_lanes_refused\":%u,\"invalid_coordinates\":%u,\"GPU_used\":false}\n",
        packets, LIE_HNW_BYTES, empty, refused);
    return 0;
}
