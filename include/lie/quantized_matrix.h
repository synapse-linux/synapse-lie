/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUANTIZED_MATRIX_H
#define LIE_QUANTIZED_MATRIX_H
#include "lie/gpu_launch.h"
#include <stddef.h>
#include <stdint.h>
#include <stdbool.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Observed device properties and constants from the compiled numerical family.
 * These are not tuning options. Device queries remain in the backend. */
typedef struct {
    uint32_t warp_size, compute_units, wmma_rows, wmma_column_waves;
    size_t shared_per_block;
    bool wmma, mfma, rdna1;
} lie_mmq_device;
typedef struct {
    uint32_t columns, rows, warp_size, waves;
    size_t shared_bytes;
    bool requested_columns;
} lie_mmq_tile_plan;
typedef struct {
    uint64_t rows, columns, grid_column_bound, channel_x, channel_y, sample_x, sample_y;
    uint32_t weight_blocks_per_row;
    bool stream_k;
} lie_mmq_grid_request;
typedef struct {
    lie_gpu_launch_grid tiled, stream, fixup;
    uint32_t block_x, block_y, fixup_block_y;
    uint32_t channel_ratio, sample_ratio, column_tiles;
    size_t fixup_floats, fixup_bytes;
    bool need_row_check, fixup_needed;
} lie_mmq_grid_plan;
/* Original encoded-format LDS footprints. Accepting storage geometry here is
 * not model admission or proof that a numerical specialization is compiled.
 * Refusal leaves the supplied output unchanged; no allocation/device access. */
bool lie_mmq_shared_bytes(uint32_t storage, uint32_t columns, uint32_t rows,
                          uint32_t warp_size, uint32_t waves, bool matrix_core,
                          size_t *bytes);
bool lie_mmq_tile_select(uint32_t storage, uint64_t columns, int32_t requested,
                         const lie_mmq_device *, lie_mmq_tile_plan *);
bool lie_mmq_grid_make(const lie_mmq_grid_request *, const lie_mmq_tile_plan *,
                       uint32_t compute_units, lie_mmq_grid_plan *);
#ifdef __cplusplus
}
#endif
#endif
