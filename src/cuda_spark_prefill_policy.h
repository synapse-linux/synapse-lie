/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_SPARK_PREFILL_POLICY_H
#define LIE_CUDA_SPARK_PREFILL_POLICY_H
#include <stdint.h>

/* Shape table of feature/dgx-spark qmm_prefill.cu at 89eb38d9.
 * The source encodings need different raw staging extents. Cap the requested
 * stage depth by an 88 KiB dynamic budget, reserving room for per-N64 flags.
 * Split-K is intentionally a separate, unchanged numerical policy. */
typedef struct {
    uint32_t bm, bn, wm, wn, stages;
} lie_spark_prefill_shape;
enum { LIE_SPARK_PREFILL_SHAPES = 12u, LIE_SPARK_PREFILL_DYNAMIC_LIMIT = 88u*1024u };

static inline lie_spark_prefill_shape lie_spark_prefill_tile(uint32_t tile) {
    const lie_spark_prefill_shape shapes[LIE_SPARK_PREFILL_SHAPES] = {
        {128,128,2,4,3}, {64,128,1,4,4}, {128,64,2,2,4}, {64,64,1,4,4},
        {128,128,2,4,4}, {128,128,2,2,3}, {128,128,2,2,4}, {128,256,2,4,3},
        {64,256,1,4,4}, {128,128,2,2,2}, {64,128,1,2,2}, {128,256,2,4,2}
    };
    return shapes[tile < LIE_SPARK_PREFILL_SHAPES ? tile : 0u];
}

static inline uint32_t lie_spark_prefill_stages(uint32_t tile, uint32_t format) {
    const lie_spark_prefill_shape s = lie_spark_prefill_tile(tile);
    /* format:0=Q8_0/K64,1=F16/K32,2=F32/K32. Native K32 permits wide tiles
     * with asynchronous prefetch without expanding/casting resident weights. */
    const uint32_t bk = format ? 32u : 64u;
    const uint32_t raw = format ? bk*(format == 2u ? 4u : 2u) : 68u;
    const uint32_t stage_bytes = s.bm*bk*2u + s.bn*raw;
    const uint32_t fit = LIE_SPARK_PREFILL_DYNAMIC_LIMIT/stage_bytes;
    return s.stages < fit ? s.stages : fit;
}

static inline uint32_t lie_spark_prefill_eligible(uint32_t m,uint32_t n,uint32_t k) {
    return m > 128u && n >= 128u && k%64u == 0u;
}
static inline uint32_t lie_spark_grouped_prefill_width(uint32_t route_tile,uint32_t output_rows) {
    return route_tile==64u&&output_rows>=128u?128u:64u;
}
#endif
