/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_Q2_TILE32_DEVICE_MAP_H
#define LIE_QUALIFICATION_Q2_TILE32_DEVICE_MAP_H
#include "q2-tile32-map.h"

/* Validate borrowed device-address spans only. Their data is not read here.
 * Invalid device bounds publish UINT32_MAX to count and leave tiles unchanged. */
static inline bool lie_q2_tile32_device_map_valid(const int32_t *bounds,
        int32_t *tiles, uint32_t *count, uint32_t expected) {
    return bounds && tiles && count && expected && expected <= LIE_Q2_T32_MAX_TILES &&
        !((uintptr_t)bounds % 4) && !((uintptr_t)tiles % 4) && !((uintptr_t)count % 4) &&
        lie_q2_t32_disjoint(bounds, 513 * sizeof(*bounds), tiles, expected * sizeof(*tiles)) &&
        lie_q2_t32_disjoint(bounds, 513 * sizeof(*bounds), count, sizeof(*count)) &&
        lie_q2_t32_disjoint(tiles, expected * sizeof(*tiles), count, sizeof(*count));
}
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qualify_q2_tile32_map_gpu(const int32_t *, int32_t *, uint32_t *, uint32_t, void *);
#ifdef __cplusplus
}
#endif
#endif
