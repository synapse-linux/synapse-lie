/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_LAUNCH_H
#define LIE_QWEN_LAUNCH_H
#include <stdint.h>
#include <stdbool.h>
/* Device-free launch dimensions. A zero grid denotes an explicitly documented
 * no-op only; consumers must never submit it to the device runtime. */
typedef struct { uint32_t x,y,z,threads; } lie_qwen_launch_grid;
#ifdef __cplusplus
extern "C" {
#endif
bool lie_qwen_rows_launch_plan(uint32_t rows,uint32_t width,uint32_t copies,lie_qwen_launch_grid *out);
#ifdef __cplusplus
}
#endif
#endif
