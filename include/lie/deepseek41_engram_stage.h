/* SPDX-License-Identifier: MIT */
#ifndef LIE_DEEPSEEK41_ENGRAM_STAGE_H
#define LIE_DEEPSEEK41_ENGRAM_STAGE_H
#include "lie/deepseek41_engram.h"
#include "lie/gpu_launch.h"
#ifdef __cplusplus
extern "C" {
#endif

enum {
    LIE_DEEPSEEK41_ENGRAM_INPUT = LIE_DEEPSEEK41_ENGRAM_COLUMNS * LIE_DEEPSEEK41_ENGRAM_WIDTH,
    LIE_DEEPSEEK41_ENGRAM_HIDDEN = 5120,
    LIE_DEEPSEEK41_ENGRAM_CHANNELS = 4,
    LIE_DEEPSEEK41_ENGRAM_OUTPUT = (LIE_DEEPSEEK41_ENGRAM_CHANNELS + 1) * LIE_DEEPSEEK41_ENGRAM_HIDDEN
};

typedef enum {
    LIE_ENGRAM_EMBEDDINGS, LIE_ENGRAM_PROJECTION, LIE_ENGRAM_Q_NORM, LIE_ENGRAM_K_NORM,
    LIE_ENGRAM_RESIDUAL, LIE_ENGRAM_PROJECTED, LIE_ENGRAM_HALF_INPUT, LIE_ENGRAM_TEXT_MASK,
    LIE_ENGRAM_STAGE_FIELD_COUNT
} lie_deepseek41_engram_field;

typedef struct { void *data; size_t bytes; } lie_deepseek41_engram_span;
typedef struct {
    /* Device pointers, in the order named by lie_deepseek41_engram_field. */
    lie_deepseek41_engram_span field[LIE_ENGRAM_STAGE_FIELD_COUNT];
} lie_deepseek41_engram_buffers;

typedef struct {
    size_t bytes[LIE_ENGRAM_STAGE_FIELD_COUNT];
    lie_gpu_launch_grid singleton, convert, gate;
} lie_deepseek41_engram_stage_plan;

/* Shape of the pinned Flash model. Embeddings are a collected table's
 * [token][24][256] BF16-rounded values in F32. Projection is the model's
 * F16 [25600][6144] tensor. Q/K norm and residual are F32; projected scratch
 * is F32 [token][5][5120]. Batched ROCm GEMM uses half-input scratch.
 * The optional U8 mask suppresses residual writes at non-text positions.
 * A null mask requires zero mask bytes. A singleton needs no half scratch. */
bool lie_deepseek41_engram_stage_plan_make(uint32_t rows, lie_deepseek41_engram_stage_plan *);
bool lie_deepseek41_engram_stage_bind(uint32_t rows, const lie_deepseek41_engram_buffers *,
                                    lie_deepseek41_engram_stage_plan *);

/* Submit on the owning HIP stream. A batched call borrows an existing rocBLAS
 * handle for that stream with host scalar pointer mode. A singleton accepts a
 * null handle. Retain weights and staging through GPU completion. Failure
 * after submission requires the owner to retire the stream's work. */
bool lie_hip_deepseek41_engram_stage(const lie_deepseek41_engram_buffers *,
                                   uint32_t rows, float eps, void *rocblas, void *stream);
#ifdef __cplusplus
}
#endif
#endif
