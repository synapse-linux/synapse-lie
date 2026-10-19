/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_VISION_LAYOUT_H
#define LIE_QWEN_VISION_LAYOUT_H
#include "lie/status.h"
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
#define LIE_GRID_DEFAULT = 0
extern "C" {
#else
#define LIE_GRID_DEFAULT
#endif
#define LIE_QWEN_VISION_MAX_GRIDS 256u
/* Canonical integer placement, independent of pixels, tokenizer and HIP. */
typedef struct lie_qwen_image_grid {
    uint32_t offset LIE_GRID_DEFAULT;
    uint32_t height LIE_GRID_DEFAULT;
    uint32_t width LIE_GRID_DEFAULT;
#ifdef __cplusplus
    bool operator==(const lie_qwen_image_grid&) const = default;
#endif
} lie_qwen_image_grid;
lie_status lie_qwen_vision_layout_validate(const lie_qwen_image_grid *,size_t,
    uint32_t max_context,lie_error *);
/* Exact selected placement/order. Callers validate the complete layout before
 * use. Outputs are unchanged on refusal; no device allocation or execution. */
lie_status lie_qwen_vision_layout_position(const lie_qwen_image_grid *,size_t,
    uint32_t physical,int32_t out[3],lie_error *);
lie_status lie_qwen_vision_layout_prefix(const lie_qwen_image_grid *,size_t,
    uint32_t *out,lie_error *);
lie_status lie_qwen_vision_layout_delta(const lie_qwen_image_grid *,size_t,
    int32_t *out,lie_error *);
/* Number of complete grid records retained by the original Prefix method:
 * includes a grid once offset < token_count; never truncates its dimensions. */
lie_status lie_qwen_vision_layout_kept(const lie_qwen_image_grid *,size_t,
    uint32_t token_count,size_t *out,lie_error *);
/* The Flash-Next executor snapshot stores native ImageGrid records at the
 * payload tail. Decode with memcpy so an unaligned byte buffer is valid.
 * The caller owns the output; it is unchanged when decoding is refused. */
lie_status lie_qwen_vision_layout_decode_native(const uint8_t *bytes,
    size_t byte_count,size_t grid_count,uint32_t max_context,
    lie_qwen_image_grid *out,size_t capacity,lie_error *);
/* Snapshot-owned grid records. The enclosing snapshot owns this C17 value;
 * consumers borrow its first count records until that snapshot retires. */
typedef struct {
    lie_qwen_image_grid grids[LIE_QWEN_VISION_MAX_GRIDS];
    size_t count;
} lie_qwen_vision_snapshot_grids;
lie_status lie_qwen_vision_snapshot_capture(const lie_qwen_image_grid *grids,
    size_t count,uint32_t token_count,lie_qwen_vision_snapshot_grids *out,
    lie_error *);
/* Compact Qwen snapshots store three little-endian u32 values per grid. */
lie_status lie_qwen_vision_snapshot_decode_le(const uint8_t *bytes,
    size_t byte_count,size_t grid_count,uint32_t max_context,
    lie_qwen_vision_snapshot_grids *out,lie_error *);
lie_status lie_qwen_vision_snapshot_encode_le(
    const lie_qwen_vision_snapshot_grids *grids,uint32_t max_context,
    uint8_t *bytes,size_t byte_count,lie_error *);
#ifdef __cplusplus
}
#endif
#undef LIE_GRID_DEFAULT
#endif
