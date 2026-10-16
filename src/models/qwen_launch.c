/* SPDX-License-Identifier: MIT */
#include "lie/qwen_launch.h"
#include <stddef.h>
static bool span(uint64_t rows, uint64_t columns, size_t bytes) {
    return !columns || rows <= SIZE_MAX / bytes / columns;
}
bool lie_qwen_rows_launch_plan(uint32_t rows, uint32_t width, uint32_t copies,
                               lie_qwen_launch_grid *out) {
    if (!out || !rows || !width || !copies || !span(rows, (uint64_t)width * copies, 4))
        return false;
    *out = (lie_qwen_launch_grid){rows, 1, 1, 256};
    return true;
}
