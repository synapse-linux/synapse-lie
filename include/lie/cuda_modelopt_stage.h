/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_MODELOPT_STAGE_H
#define LIE_CUDA_MODELOPT_STAGE_H
#include "lie/cuda_qwen_buffers.h"
#include "lie/qwen_ple_pipeline.h"
#ifdef __cplusplus
extern "C" {
#endif
/* TensorFold forward.py::stage/stage_ple_rows for a borrowed buffer window.
 * The caller first observes ready==1, then stages token IDs and every PLE
 * segment into disjoint row ranges, and finally records the staged event.
 * No pinned HOST range may be reused until ready==1 again. A successful
 * stage call queues H2D copies only; the caller owns buffer and ticket loans
 * through the relevant HOST copy, then the buffer loan through CUDA finish.
 * The table ticket may be released after stage_ple_rows returns successfully. */
lie_status lie_cuda_modelopt_stage_ready(const lie_cuda_qwen_buffers_view *,uint32_t *,lie_error *);
lie_status lie_cuda_modelopt_stage_tokens(const lie_cuda_qwen_buffers_view *,
    const int32_t *,uint32_t rows,lie_error *);
/* at and count are n-gram head rows, as in Python's stage_ple_rows(at).
 * Result is a completed mapped gather loan from the shared reactive pipeline.
 * Table binding and buffer view must remain live. */
lie_status lie_cuda_modelopt_stage_ple_rows(const lie_cuda_qwen_buffers_view *,
    const lie_qwen_ple_weights *,const lie_qwen_ple_pipeline_result *,
    uint32_t at,uint32_t count,lie_error *);
lie_status lie_cuda_modelopt_stage_finish(const lie_cuda_qwen_buffers_view *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
