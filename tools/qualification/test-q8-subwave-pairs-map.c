/* SPDX-License-Identifier: MIT */
/* C17 public-header compatibility; the reduction/launch proof is separate. */
#include "q8-subwave-pairs-map.h"
#include "q8-subwave-pairs-binding.h"
#include <assert.h>
#include <stdio.h>

int main(void) {
    unsigned positions = 0;
    for (uint32_t thread = 0; thread < 32; ++thread) {
        for (uint32_t part = 0; part < 2; ++part) {
            for (uint32_t step = 0; step < 10; ++step) {
                const lie_q8_subwave_owner c =
                    lie_q8_subwave_coordinate(thread, part, step);
                assert(c.row_in_pair == thread / 16);
                assert(c.logical_lane == 2 * (thread % 16) + part);
                assert(c.kb == c.logical_lane / 4 + 8 * step);
                assert(c.kqs == 2 * (c.logical_lane % 4));
                ++positions;
            }
        }
    }
    assert(positions == 640);
    puts("{\"CPU_only\":true,\"C17_headers\":true,\"coordinates_checked\":640}");
    return 0;
}
