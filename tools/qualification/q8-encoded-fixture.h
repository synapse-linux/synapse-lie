/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFY_Q8_ENCODED_FIXTURE_H
#define LIE_QUALIFY_Q8_ENCODED_FIXTURE_H
#include "q8-encoded-reference.h"
/* Caller owns mutable, disjoint buffers described by the borrowed view.
 * Synthetic encoded operands only; no model weights or quantizer algorithm. */
static inline void lie_q8_fixture_u16(unsigned char *p, uint16_t value) {
    p[0] = (unsigned char)value;
    p[1] = (unsigned char)(value >> 8);
}
static inline bool lie_q8_reference_fixture(lie_q8_reference_view *v, unsigned pattern) {
    if (!lie_q8_reference_geometry(v) || pattern >= 5) return false;
    uintptr_t w_begin = (uintptr_t)v->weights, x_begin = (uintptr_t)v->input;
    if (w_begin + v->weight_bytes > x_begin &&
        x_begin + v->input_bytes > w_begin) return false;
    unsigned char *weights = (unsigned char *)v->weights, *input = (unsigned char *)v->input;
    for (uint32_t row = 0; row < v->m; ++row)
        for (uint32_t group = 0; group < v->k / 32; ++group) {
            unsigned char *w = weights + ((size_t)row * (v->k / 32) + group) * 34;
            uint32_t key = row * 59u + group * 83u + 47u;
            uint16_t scale = (uint16_t)(((8 + key % 9) << 10) | (key & 1023u) |
                                      ((key & 1) ? 0x8000u : 0));
            if (pattern == 3) scale = (uint16_t)(1 + key % 1023);
            if (pattern == 4) scale = 0;
            lie_q8_fixture_u16(w, scale);
            for (uint32_t j = 0; j < 32; ++j) {
                uint32_t code = row * 71u + group * 43u + j * 29u + 17u;
                if (pattern == 1) code = (j + row + group) % 2 ? 128u : 127u;
                if (pattern == 2 && (j + group) % 5) code = 0;
                w[2 + j] = (unsigned char)code;
            }
        }
    memset(input, 0xa7, v->input_bytes); /* Includes padding not read by K. */
    for (uint32_t group = 0; group < v->k / 32; ++group) {
        unsigned char *x = input + (size_t)group * 36;
        uint32_t key = group * 97u + 29u;
        uint16_t scale = (uint16_t)(((8 + key % 9) << 10) | (key & 1023u));
        if (pattern == 3) scale = (uint16_t)(1 + key % 1023);
        lie_q8_fixture_u16(x, scale);
        lie_q8_fixture_u16(x + 2, 0x7e01u); /* Auxiliary sum is deliberately not a scale. */
        for (uint32_t j = 0; j < 32; ++j) {
            uint32_t code = group * 19u + j * 67u + 23u;
            if (pattern == 1) code = (j + group) % 2 ? 127u : 128u;
            x[4 + j] = (unsigned char)code;
        }
    }
    return true;
}
/* Same controlled mutation for CPU fixture checks and real graph replay.
 * Only active input codes/scales change; weights, sums and padding stay. */
static inline bool lie_q8_reference_fixture_variant(lie_q8_reference_view *v,
    unsigned pattern, unsigned change, unsigned bank) {
    if (change > 3 || bank > 3 || !lie_q8_reference_fixture(v, pattern)) return false;
    if (change || bank) for (uint32_t group = 0; group < v->k / 32; ++group) {
        unsigned char *b = (unsigned char *)v->input + (size_t)group * 36;
        for (unsigned j = 0; j < 32; ++j)
            b[4 + j] ^= (unsigned char)(change * 13 + bank * 7);
        if (change) lie_q8_fixture_u16(b, (uint16_t)(0x3000 + change * 32));
    }
    return true;
}
#endif
