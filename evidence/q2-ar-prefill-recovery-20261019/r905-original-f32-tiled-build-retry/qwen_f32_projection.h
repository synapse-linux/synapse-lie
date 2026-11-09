/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_F32_PROJECTION_H
#define LIE_QWEN_F32_PROJECTION_H
#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>
#ifdef __cplusplus
extern "C" {
#endif
/* Diagnostic original-F32 stack projection: weights[m][k], input[rows][k],
 * output[rows][m]. Borrowed device spans and one stream remain owned by the
 * caller until completion. Selection is not a launch or qualification. */
typedef struct {
    const float *weights, *input;
    float *output;
    size_t weight_bytes, input_bytes, output_bytes;
    uint32_t storage, rows, m, k;
} lie_qwen_f32_projection_binding;
typedef struct {
    uint32_t variant, grid_x, grid_y, threads, tile_m, tile_n, tile_k;
    size_t shared_bytes;
} lie_qwen_f32_projection_plan;
enum { LIE_QWEN_F32_STACK_TILE32_K32 = 1 };

static inline bool lie_qwen_f32_projection_plan_make(
    const lie_qwen_f32_projection_binding *b,lie_qwen_f32_projection_plan *out) {
    if(!b||!out||b->storage!=0||b->rows!=2048||
       (b->m!=96&&b->m!=513)||b->k!=2560||
       !b->weights||!b->input||!b->output)return false;
    const size_t wb=(size_t)b->m*b->k*sizeof(float);
    const size_t xb=(size_t)b->rows*b->k*sizeof(float);
    const size_t yb=(size_t)b->rows*b->m*sizeof(float);
    const uintptr_t w=(uintptr_t)b->weights,x=(uintptr_t)b->input,y=(uintptr_t)b->output;
    if(b->weight_bytes<wb||b->input_bytes<xb||b->output_bytes<yb||
       w%16||x%16||y%4||w>UINTPTR_MAX-wb||x>UINTPTR_MAX-xb||y>UINTPTR_MAX-yb||
       (y<w+wb&&w<y+yb)||(y<x+xb&&x<y+yb))return false;
    const lie_qwen_f32_projection_plan p={
        LIE_QWEN_F32_STACK_TILE32_K32,(b->m+31)/32,b->rows/32,256,32,32,32,
        2u*32u*33u*sizeof(float)};
    *out=p;return true;
}
#ifdef __cplusplus
}
#endif
#endif
