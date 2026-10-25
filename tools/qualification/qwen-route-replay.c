/* SPDX-License-Identifier: MIT */
#include "qwen-route-capture.h"
#include <stdio.h>
#include <inttypes.h>

/* CPU-only replay of already captured counts through the original encoder. */
int main(void) {
    uint32_t counts[512];
    int32_t map[6819];
    char data[LIE_ROUTE_CAPTURE_BYTES];
    for (size_t i = 0; i < 512; ++i)
        if (scanf("%" SCNu32, &counts[i]) != 1 || counts[i] > 2048) return 2;
    char extra;
    if (scanf(" %c", &extra) != EOF) return 2;
    lie_qwen_route_state state = {0};
    size_t tiles = 0;
    if (!lie_qwen_route_prepare(counts, 512, 2048, 10, true, map, 6819,
                                &state, &tiles)) return 3;
    size_t bytes = lie_route_capture_format(data, sizeof(data), 1, counts,
                                            map, tiles, &state);
    return !bytes || fwrite(data, 1, bytes, stdout) != bytes ? 4 : 0;
}
