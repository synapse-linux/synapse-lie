/* SPDX-License-Identifier: MIT */
/* CPU address/ownership checks only; no numerical model or GPU execution. */
#include "q2-feature64-plan.h"
#include "lie/gguf.h"
#include <assert.h>
#include <stdalign.h>
#include <stdio.h>
#include <string.h>

static unsigned refusals;
static void refuse(const lie_qwen_routed_request *r, const lie_qwen_routed_bindings *b) {
    lie_qwen_routed_plan out, before;
    memset(&out, 0xa5, sizeof out);
    memcpy(&before, &out, sizeof out);
    assert(!lie_q2_feature64_plan_make(r, b, &out));
    assert(!memcmp(&out, &before, sizeof out));
    ++refusals;
}

static void ownership(void) {
    unsigned char output[48 * 2560] = {0};
    unsigned comparisons = 0;
    for (unsigned block = 0; block < 40; ++block) {
        for (unsigned tid = 0; tid < 128; ++tid) {
            const unsigned native_tid = tid + 128 * (block & 1);
            const unsigned row = block * 64 + tid / 2;
            assert(row == (block / 2) * 128 + native_tid / 2);
            for (unsigned kb = 0; kb < 20; kb += 2) {
                const unsigned sb = kb + (tid & 1);
                const unsigned native_sb = kb + (native_tid & 1);
                assert(row * 252 + (sb / 8) * 84 + 16 + (sb % 8) / 4 * 32 ==
                    ((block / 2) * 128 + native_tid / 2) * 252 +
                    (native_sb / 8) * 84 + 16 + (native_sb % 8) / 4 * 32);
                ++comparisons;
            }
            for (unsigned j = 0; j < 3; ++j) {
                for (unsigned l = 0; l < 8; ++l) {
                    const unsigned token = j * 16 + (tid & 15);
                    const unsigned feature = block * 64 + (tid / 32) * 16 +
                                             2 * l + (tid % 32) / 16;
                    const unsigned native_feature = (block / 2) * 128 +
                        (native_tid / 32) * 16 + 2 * l + (native_tid % 32) / 16;
                    assert(feature == native_feature && feature < 2560);
                    assert(output[token * 2560 + feature]++ == 0);
                }
            }
        }
    }
    for (unsigned i = 0; i < sizeof output; ++i) assert(output[i] == 1);
    assert(comparisons == 51200);
    unsigned char codes[64 * 4] = {0}, affine[64 * 4] = {0}, act[8 * 49] = {0};
    for (unsigned tid = 0; tid < 128; ++tid) {
        const unsigned row = tid / 2, col = tid & 1;
        for (unsigned part = 0; part < 2; ++part) {
            const unsigned chunk = 2 * col + part;
            const unsigned swizzled = row * 4 + (chunk ^ ((row >> 1) & 3));
            assert(swizzled < sizeof codes && codes[swizzled]++ == 0);
            assert(affine[chunk * 64 + row]++ == 0);
        }
        for (unsigned i = 0; i < 3; ++i) {
            const unsigned chunk = tid + 128 * i;
            const unsigned token = chunk / 8, quarter = chunk % 8;
            assert(token < 48 && act[quarter * 49 + token]++ == 0);
        }
    }
    for (unsigned i = 0; i < sizeof codes; ++i) assert(codes[i] == 1 && affine[i] == 1);
    for (unsigned q = 0; q < 8; ++q) {
        for (unsigned t = 0; t < 48; ++t) assert(act[q * 49 + t] == 1);
        assert(act[q * 49 + 48] == 0);
    }
    /* Every native WMMA consumer address still has one producer, including
     * zero padding within every last live 16-token fragment. */
    for (unsigned rows = 1; rows <= 48; ++rows) {
        const unsigned live_tiles = (rows + 15) / 16;
        for (unsigned j = 0; j < live_tiles; ++j)
            for (unsigned q = 0; q < 8; ++q)
                for (unsigned lane = 0; lane < 16; ++lane)
                    assert(act[q * 49 + j * 16 + lane] == 1);
    }
}

int main(void) {
    alignas(16) unsigned char weights[64] = {0}, input[64] = {0}, output[64] = {0};
    int32_t tiles[2] = {0}, bounds[2] = {0}, rows[2] = {0};
    float inverse[2] = {1, 1};
    lie_qwen_routed_request r = {LIE_QWEN_ROUTED_Q2_SCALED_HALF,
        LIE_GGUF_Q2_K, 48, 657, 2560, 640, false};
    lie_qwen_routed_bindings b = {0};
    b.weights = weights; b.input = input; b.output_half = output;
    b.tiles = tiles; b.bounds = bounds; b.rows_in = b.rows_out = rows; b.inverse = inverse;
    lie_qwen_routed_plan p, native;
    assert(lie_q2_feature64_plan_make(&r, &b, &p));
    assert(p.grid.x == 40 && p.grid.y == 657 && p.grid.z == 1 && p.grid.threads == 128);
    assert(p.tile_rows == 48 && !p.fixed_iq2_bounds && p.last_error_query);
    assert(lie_qwen_routed_plan_make(&r, &native));
    assert(native.grid.x == 20 && native.grid.y == 657 && native.grid.threads == 256);
    b.output_half = output + 2;  /* Preserve the native misaligned-half fallback. */
    assert(lie_q2_feature64_plan_make(&r, &b, &p)); b.output_half = output;
    refuse(NULL, &b); refuse(&r, NULL);
    assert(!lie_q2_feature64_plan_make(&r, &b, NULL));
    for (unsigned i = 0; i < 8; ++i) {
        lie_qwen_routed_request bad = r;
        switch (i) {
        case 0: bad.m = 2559; break;
        case 1: bad.k = 768; break;
        case 2: bad.tile_rows = 16; break;
        case 3: bad.tile_rows = 64; break;
        case 4: bad.tiles = 0; break;
        case 5: bad.packed = true; break;
        case 6: bad.storage_type = LIE_GGUF_Q8_0; break;
        case 7: bad.operation = LIE_QWEN_ROUTED_Q2; break;
        }
        refuse(&bad, &b);
    }
    for (unsigned i = 0; i < 19; ++i) {
        lie_qwen_routed_bindings bad = b;
        switch (i) {
        case 0: bad.weights = NULL; break;
        case 1: bad.input = NULL; break;
        case 2: bad.tiles = NULL; break;
        case 3: bad.bounds = NULL; break;
        case 4: bad.rows_in = NULL; break;
        case 5: bad.rows_out = NULL; break;
        case 6: bad.inverse = NULL; break;
        case 7: bad.output_half = NULL; break;
        case 8: bad.weights = weights + 1; break;
        case 9: bad.input = input + 2; break;
        case 10: bad.tiles = (const int32_t *)((const unsigned char *)tiles + 1); break;
        case 11: bad.bounds = (const int32_t *)((const unsigned char *)bounds + 1); break;
        case 12: bad.rows_in = bad.rows_out = (const int32_t *)((const unsigned char *)rows + 1); break;
        case 13: bad.inverse = (const float *)((const unsigned char *)inverse + 1); break;
        case 14: bad.output_half = output + 1; break;
        case 15: bad.rows_in = rows + 1; break;
        case 16: bad.up = weights; break;
        case 17: bad.swiglu_gate = inverse; break;
        case 18: bad.output = output; break;
        }
        refuse(&r, &bad);
    }
    ownership();
    printf("{\"CPU_only\":true,\"refusals\":%u,\"weight_address_pairs\":51200,"
           "\"output_owners\":122880,\"LDS_code_slots\":256,\"activation_slots\":384}\n", refusals);
    return 0;
}
