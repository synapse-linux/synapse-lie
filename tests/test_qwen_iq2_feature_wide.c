/* SPDX-License-Identifier: MIT */
#include "lie/qwen_iq2_commit.h"
#ifdef NDEBUG
#undef NDEBUG
#endif
#include <assert.h>
#include <stdio.h>

int main(void) {
    const uint32_t widths[] = {64, 128};
    unsigned refusals = 0;
    for (unsigned width = 0; width < 2; ++width) {
        const uint32_t rows = widths[width];
        const lie_qwen_iq2_commit_request base = {
            {LIE_QWEN_ROUTED_IQ2_PAIR, 16, rows, 512, 640, 2560, false},
            2048, 512, 10, true, true, true};
        assert(lie_qwen_iq2_feature_wide_select(&base, rows));
        assert(!lie_qwen_iq2_feature_wide_select(&base, widths[1-width]));
        assert(lie_qwen_iq2_commit_select(&base) == (rows == 128));
        assert(lie_qwen_iq2_narrow_commit_select(&base) == (rows == 64));
        assert(!lie_qwen_iq2_feature_wide_select(NULL, rows));
        const uint32_t invalid[] = {0, 1, 32, 256, UINT32_MAX};
        for (unsigned i = 0; i < sizeof(invalid)/sizeof(*invalid); ++i) {
            assert(!lie_qwen_iq2_feature_wide_select(&base, invalid[i]));
            ++refusals;
        }
        for (unsigned fault = 0; fault < 18; ++fault) {
            lie_qwen_iq2_commit_request r = base;
            switch (fault) {
            case 0: r.enabled = false; break;
            case 1: r.qualified_target = false; break;
            case 2: r.ordinary_prefill = false; break;
            case 3: r.tokens = 1; break;
            case 4: r.tokens = 8; break;
            case 5: r.tokens = 2047; break;
            case 6: r.tokens = 2049; break;
            case 7: r.experts = 511; break;
            case 8: r.used = 9; break;
            case 9: r.routed.tile_rows = widths[1-width]; break;
            case 10: r.routed.tile_rows = 32; break;
            case 11: r.routed.packed = true; break;
            case 12: r.routed.m = 639; break;
            case 13: r.routed.k = 2304; break;
            case 14: r.routed.storage_type = 10; break;
            case 15: r.routed.operation = LIE_QWEN_ROUTED_F16_PAIR; break;
            case 16: r.routed.tiles = 0; break;
            case 17: r.routed.operation = LIE_QWEN_ROUTED_Q2; break;
            }
            assert(!lie_qwen_iq2_feature_wide_select(&r, rows));
            ++refusals;
        }
    }
    assert(refusals == 46);
    puts("IQ2 feature-wide shared phase/width admission passed; no GPU work");
    return 0;
}
