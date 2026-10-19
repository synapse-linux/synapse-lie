/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_VISION_LAUNCH_H
#define LIE_QWEN_VISION_LAUNCH_H
#include "lie/gpu_launch.h"
#ifdef __cplusplus
extern "C" {
#endif
enum {LIE_QWEN_VISION_HIDDEN=1152,LIE_QWEN_VISION_PATCH_DIM=1536,
      LIE_QWEN_VISION_THREADS=256,LIE_QWEN_VISION_KERNEL_HEADS=16};
typedef struct {
    lie_gpu_launch_grid grid;
    uint32_t values; /* Original Softmax<4/8/16/32/0> specialization. */
} lie_qwen_vision_softmax_plan;
/* Integer-only, device-free geometry. Preserve original unsigned indexing;
 * reject zero/overflow before enqueue. Output is unchanged on refusal. */
/* Original encoder patch geometry after its bounded RGB resize. */
bool lie_qwen_vision_image_grid(uint32_t count,uint32_t grid_width);
bool lie_qwen_vision_flat_launch(uint32_t count,uint32_t width,lie_gpu_launch_grid *);
bool lie_qwen_vision_norm_launch(uint32_t rows,uint32_t width,lie_gpu_launch_grid *);
bool lie_qwen_vision_softmax_launch(uint32_t length,uint32_t rows,
    lie_qwen_vision_softmax_plan *);
#ifdef __cplusplus
}
#endif
#endif
