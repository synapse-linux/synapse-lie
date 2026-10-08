/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_DENSE_WEIGHTS_H
#define LIE_QWEN_DENSE_WEIGHTS_H
#include "lie/weights.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Single-rank, whole-matrix metadata representation of
 * weights.py::dense/face for ModelOpt linears.
 * The pinned index owns every source. No payload, cast, stack, or GPU work is
 * performed by these bindings. A later loader preserves the part/run order. */
typedef enum {
    LIE_QWEN_DENSE_PLAIN=1,
    LIE_QWEN_DENSE_MXFP8=2,
    LIE_QWEN_DENSE_FP8_BLOCK=3
} lie_qwen_dense_kind;
typedef struct {
    lie_qwen_dense_kind kind;
    lie_weight_component weight,scale;
    uint32_t rows,columns;
} lie_qwen_dense_weight;
#define LIE_QWEN_DENSE_FACE_PART_LIMIT 16u
typedef struct {
    lie_qwen_dense_kind kind;
    uint32_t first,parts,rows;
} lie_qwen_dense_run;
typedef struct {
    lie_qwen_dense_weight part[LIE_QWEN_DENSE_FACE_PART_LIMIT];
    lie_qwen_dense_run run[LIE_QWEN_DENSE_FACE_PART_LIMIT];
    uint32_t parts,runs,rows,columns;
} lie_qwen_dense_face;

/* stem excludes .weight but includes the checkpoint's selected prefix.
 * FP8 block scale_inv takes precedence over weight_scale, exactly as in the
 * original reader. A failed bind leaves out unchanged. */
lie_status lie_qwen_dense_weight_bind(const lie_weight_index *,const char *stem,
                                      lie_qwen_dense_weight *out,lie_error *);
/* Like weights.py::face, adjacent block/BF16 parts form runs. A stack mixing
 * MXFP8 with either BF16 or block FP8 is rejected. All parts share K. */
lie_status lie_qwen_dense_face_bind(const lie_weight_index *,const char *const *stems,
                                    uint32_t count,lie_qwen_dense_face *out,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
