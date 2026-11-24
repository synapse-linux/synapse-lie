/* SPDX-License-Identifier: MIT */
#ifndef LIE_QWEN_Q8_GENERIC_CU_H
#define LIE_QWEN_Q8_GENERIC_CU_H
#include "lie/qwen_vector.h"
#include "lie/gpu_graphs.h"
#ifdef __cplusplus
extern "C" {
#endif
/* R806 complete-consumer admission: original Q8_0/Q8_1, one ordinary AR
 * row, gfx1151 only in the linked numerical target. CAPTURE describes the
 * body that constructs the later replay. Unknown context stays native.
 * Prefill, MTP, other rows, shapes and device types have no admission here. */
bool lie_qwen_q8_generic_cu_eligible(const lie_qwen_dense_request *,
    bool ordinary_decode,lie_gpu_graph_body_route);
/* A successful unselected attempt enqueues nothing; the caller retains its
 * exact existing native launcher. Selected means a successful CU enqueue.
 * No error falls back. Eager warmup prepares the module once; capture never
 * initializes/queries a module. Direct capture without warmup stays native.
 * Borrowed spans/stream; no allocation, quantization, wait or model forward. */
int lie_hip_qwen_q8_generic_cu_try(const void *weights,const void *input,
    float *output,const lie_qwen_dense_request *,bool ordinary_decode,
    void *stream,bool *selected);
#ifdef __cplusplus
}
#endif
#endif
