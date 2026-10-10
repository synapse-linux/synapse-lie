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
 * Match ModelOpt weights.py::dense: E4M3 with `.weight_scale_inv` selects
 * 128x128 block FP8 first; otherwise U8 `.weight_scale` selects MXFP8. Plain
 * dense inputs are BF16/F16/F32. A failed bind leaves out unchanged. */
lie_status lie_qwen_dense_weight_bind(const lie_weight_index *,const char *stem,
                                      lie_qwen_dense_weight *out,lie_error *);
/* Like ModelOpt weights.py::face, adjacent block-FP8/BF16 parts retain ordered
 * runs; MXFP8 parts concatenate only when all parts are MXFP8. A mixed
 * MXFP8/BF16 or MXFP8/block-FP8 face is rejected. All parts share K. */
lie_status lie_qwen_dense_face_bind(const lie_weight_index *,const char *const *stems,
                                    uint32_t count,lie_qwen_dense_face *out,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
