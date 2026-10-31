/* SPDX-License-Identifier: MIT */
#include "ssm-grid8-map.h"
#include <assert.h>
#include <stdio.h>
int main(void) {
    unsigned seen[64][16] = {{0}}, different = 0;
    for (uint32_t by = 0; by < 64; ++by) {
        for (uint32_t bx = 0; bx < 16; ++bx) {
            const uint64_t linear = (uint64_t)by * 16u + bx;
            const uint64_t group = linear / (8u * 16u);
            const uint64_t within = linear % (8u * 16u);
            const uint64_t feature = group * 8u + within % 8u;
            const uint64_t token = within / 8u;
            lie_ssm_grid_tile actual = {99, 99};
            assert(lie_ssm_grid8_fixed_map(16, 64, bx, by, &actual));
            assert(actual.feature == feature && actual.token == token);
            assert(actual.feature < 64 && actual.token < 16);
            ++seen[actual.feature][actual.token];
            const lie_ssm_grid_tile parent = lie_ssm_grid4_fixed_unchecked(bx, by);
            different += actual.feature != parent.feature || actual.token != parent.token;
        }
    }
    for (unsigned feature = 0; feature < 64; ++feature)
        for (unsigned token = 0; token < 16; ++token)
            assert(seen[feature][token] == 1);
    assert(different == 960);
    for (unsigned kind = 0; kind < 5; ++kind) {
        lie_ssm_grid_tile out = {123, 456};
        assert(!lie_ssm_grid8_fixed_map(kind == 0 ? 8 : 16, kind == 1 ? 32 : 64,
            kind == 2 ? 16 : 0, kind == 3 ? 64 : 0, kind == 4 ? NULL : &out));
        assert(out.feature == 123 && out.token == 456);
    }
    puts("SSM group8: 1024 exact coordinates, bijection and refusal checks passed");
    return 0;
}
