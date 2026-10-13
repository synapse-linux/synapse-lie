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

/* experts_prefill.cu::Pre chooses pipeline depth from one route/weight stage.
 * IQ2/Q2 source blocks here span four K64 MMA tiles, so the activation and
 * packed-weight rings have separate depths. Preserve a two-CTA 48 KiB class
 * where it already fits; otherwise use the 88 KiB dynamic budget for overlap.
 * The 32-row packed bytes are lossless SP02 tiles, not TensorFold affine4. */
typedef struct {
    uint32_t bm,bn,x_stages,weight_stages,threads,shared_bytes;
} lie_spark_expert_prefill_shape;
static inline lie_spark_expert_prefill_shape lie_spark_expert_prefill_launch(
    uint32_t route_tile,uint32_t output_rows,uint32_t packed,uint32_t gate_up,
    uint32_t shared_expert) {
    const uint32_t bm=route_tile==64u?64u:16u;
    const uint32_t bn=lie_spark_grouped_prefill_width(route_tile,output_rows);
    const uint32_t weight=packed?(bn/32u)*(gate_up?4224u:2688u):
        bn*88u*(gate_up?2u:1u);
    const uint32_t activation=bm*64u*2u;
    const uint32_t baseline=3u*activation+2u*weight;
    const uint32_t extended=4u*activation+3u*weight;
    /* Matched 8K all-feature runs found the wide IQ2 4/3 variant 1.18%
     * slower in prefill than 3/2. Keep the source-depth extension for the
     * explicit short route tile while its separate shape is qualified. */
    const uint32_t deeper=packed&&route_tile==16u&&
        extended<=LIE_SPARK_PREFILL_DYNAMIC_LIMIT&&
        (baseline>48u*1024u||extended<=48u*1024u);
    const uint32_t xs=deeper?4u:3u,ws=deeper?3u:2u;
    /* The fused Q8 branch shares this launch's dynamic allocation, but keeps
     * its own three-activation/two-weight K64 pipeline. A packed routed tile
     * can be smaller than that branch, notably Q2 down at BM64/BN128. */
    const uint32_t shared_bytes=shared_expert?
        3u*activation+2u*bn*88u*(gate_up?2u:1u):0u;
    const uint32_t routed_bytes=xs*activation+ws*weight;
    return (lie_spark_expert_prefill_shape){bm,bn,xs,ws,
        bm==64u&&bn==128u?256u:128u,
        routed_bytes>shared_bytes?routed_bytes:shared_bytes};
}
#endif
