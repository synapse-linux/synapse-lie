/* SPDX-License-Identifier: MIT */
#ifndef LIE_QUALIFICATION_QWEN_ROUTE_CAPTURE_H
#define LIE_QUALIFICATION_QWEN_ROUTE_CAPTURE_H
#include "lie/qwen_route.h"

/* Private C1/PP2048 diagnostic, never linked into the normal product. It
 * serializes only the host metadata already owned by the C17 route encoder.
 * No model values, allocation, GPU reads or synchronization are performed. */
enum { LIE_ROUTE_CAPTURE_BYTES = 131072, LIE_ROUTE_CAPTURE_EVENTS = 48 };
size_t lie_route_capture_format(char *, size_t, uint32_t sequence,
    const uint32_t *counts, const int32_t *map, size_t map_tiles,
    const lie_qwen_route_state *);
#endif
