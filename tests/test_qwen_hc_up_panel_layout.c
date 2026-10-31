/* SPDX-License-Identifier: MIT */
/* Integer/raw-bit transport fixture only; no CPU model or GEMM forward. */
#include "hc_up_panel_layout.h"
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define REQUIRE(x) do { if (!(x)) { \
    fprintf(stderr, "HC panel check failed at line %d: %s\n", __LINE__, #x); \
    exit(1); \
} } while (0)

int main(void) {
    const size_t n = LIE_HC_UP_PANEL_ELEMENTS;
    uint16_t *source = malloc(n * sizeof(*source));
    uint16_t *snapshot = malloc(n * sizeof(*snapshot));
    uint16_t *packed = malloc((n + 16u) * sizeof(*packed));
    uint16_t *roundtrip = calloc(n, sizeof(*roundtrip));
    unsigned char *seen = calloc(n, 1u);
    unsigned char bit_patterns[65536] = {0};
    REQUIRE(source && snapshot && packed && roundtrip && seen);
    for (size_t i = 0; i < n; ++i)
        source[i] = (uint16_t)(i * UINT64_C(40503) + UINT64_C(17));
    memcpy(snapshot, source, n * sizeof(*source));
    for (size_t i = 0; i < n + 16u; ++i) packed[i] = UINT16_C(0xa5d3);
    uint16_t *data = packed + 8;

    for (uint32_t row = 0; row < LIE_HC_UP_PANEL_ROWS; ++row) {
        for (uint32_t k = 0; k < LIE_HC_UP_PANEL_K; ++k) {
            uint32_t from = UINT32_MAX, to = UINT32_MAX;
            REQUIRE(lie_hc_up_panel_coordinate(row, k, &from, &to));
            REQUIRE(from < n && to < n && !seen[to]);
            data[to] = source[from];
            seen[to] = 1;
        }
    }

    /* Independent enumeration: stream-major source versus linear K32 panel
     * storage. It does not call either coordinate function for its oracle. */
    size_t checked = 0;
    for (size_t row_tile = 0; row_tile < 40u; ++row_tile) {
        for (size_t k_tile = 0; k_tile < 10u; ++k_tile) {
            const size_t base = (row_tile * 10u + k_tile) * 8192u;
            for (size_t item = 0; item < 8192u; ++item) {
                const size_t logical = row_tile * 256u + item / 32u;
                const size_t stream = logical & 3u;
                const size_t hidden = logical >> 2;
                const size_t col = k_tile * 32u + item % 32u;
                const size_t physical = (stream * 2560u + hidden) * 320u + col;
                const size_t offset = base + item;
                uint32_t from = UINT32_MAX, to = UINT32_MAX;
                REQUIRE(lie_hc_up_panel_coordinate((uint32_t)logical,
                    (uint32_t)col, &from, &to));
                REQUIRE(from == physical && to == offset);
                REQUIRE(seen[offset] && data[offset] == source[physical]);
                bit_patterns[data[offset]] = 1;
                roundtrip[physical] = data[offset];
                ++checked;
            }
        }
    }
    REQUIRE(checked == n);
    REQUIRE(memcmp(source, snapshot, n * sizeof(*source)) == 0);
    REQUIRE(memcmp(source, roundtrip, n * sizeof(*source)) == 0);
    for (size_t i = 0; i < 65536u; ++i) REQUIRE(bit_patterns[i]);
    for (size_t i = 0; i < 8u; ++i)
        REQUIRE(packed[i] == UINT16_C(0xa5d3) &&
                packed[n + 8u + i] == UINT16_C(0xa5d3));

    uint32_t a = 17, b = 23;
    REQUIRE(!lie_hc_up_panel_coordinate(10240u, 0, &a, &b));
    REQUIRE(!lie_hc_up_panel_coordinate(0, 320u, &a, &b));
    REQUIRE(!lie_hc_up_panel_coordinate(UINT32_MAX, 0, &a, &b));
    REQUIRE(!lie_hc_up_panel_coordinate(0, UINT32_MAX, &a, &b));
    REQUIRE(!lie_hc_up_panel_coordinate(0, 0, NULL, &b));
    REQUIRE(!lie_hc_up_panel_coordinate(0, 0, &a, NULL));
    REQUIRE(!lie_hc_up_panel_coordinate(0, 0, &a, &a));
    REQUIRE(a == 17 && b == 23);

    /* A modified raw payload must cease to equal its original reference. */
    data[0] ^= UINT16_C(1);
    REQUIRE(data[0] != source[0]);
    data[0] ^= UINT16_C(1);
    REQUIRE(data[0] == source[0]);
    free(seen); free(roundtrip); free(packed); free(snapshot); free(source);
    puts("PASS: 3276800 coordinates, all65536 raw half patterns, guards, roundtrip and seven refusals; no GPU or model forward");
    return 0;
}
