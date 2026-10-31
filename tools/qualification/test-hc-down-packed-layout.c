// SPDX-License-Identifier: MIT
// Exhaustive coordinates and original half bit patterns; no GPU arithmetic.
#include "hc-down-packed-layout.h"
#include <assert.h>
#include <stdio.h>
#include <string.h>

int main(void) {
    uint16_t original[64 * 256], packed[64 * 256];
    unsigned char written[64 * 256];
    unsigned checked = 0;
    for (unsigned bank = 0; bank < 4; ++bank) {
        memset(written, 0, sizeof written);
        for (unsigned row = 0; row < 64; ++row) {
            for (unsigned k = 0; k < 256; ++k) {
                unsigned logical = row * 256 + k;
                unsigned physical = lie_hcd_packed_offset(row, k, 256);
                assert(physical < 64 * 256 && !written[physical]);
                written[physical] = 1;
                original[logical] = (uint16_t)(bank * 16384 + logical);
                packed[physical] = original[logical];
            }
        }
        for (unsigned row = 0; row < 64; ++row) {
            for (unsigned k = 0; k < 256; k += 16) {
                for (unsigned half = 0; half < 2; ++half) {
                    unsigned start = k + half * 8;
                    unsigned p = lie_hcd_packed_offset(row, start, 256);
                    assert(p % 8 == 0 && p / 256 == row && (p + 7) / 256 == row);
                    for (unsigned e = 0; e < 8; ++e) {
                        assert(lie_hcd_packed_offset(row, start + e, 256) == p + e);
                        assert(packed[p + e] == original[row * 256 + start + e]);
                        ++checked;
                    }
                }
            }
        }
    }
    assert(checked == 65536);
    printf("{\"GPU_used\":false,\"raw_half_patterns\":%u,\"bijection_aligned_packets_logical_K16_order\":true}\n", checked);
    return 0;
}
