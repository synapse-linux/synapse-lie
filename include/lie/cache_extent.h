/* SPDX-License-Identifier: MIT */
#ifndef LIE_CACHE_EXTENT_H
#define LIE_CACHE_EXTENT_H
#include "lie/executor.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef struct { uint32_t physical_positions,blocks; } lie_cache_extent;
/* Metadata only: max(minimum_positions, logical_positions + reserve_positions)
 * and ceil(physical_positions / block_rows). No allocation, device or model
 * dependency. The reserve never changes the caller's logical token limit.
 * Failure leaves output untouched; zero logical/block rows and U32 overflow
 * are refused before publishing geometry. */
lie_status lie_cache_extent_plan(uint32_t logical_positions,uint32_t reserve_positions,
    uint32_t minimum_positions,uint32_t block_rows,lie_cache_extent *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
