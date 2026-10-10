/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN_SERIAL_WARM_H
#define LIE_CUDA_QWEN_SERIAL_WARM_H
#include "lie/cuda_qwen_serial.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef enum {LIE_QSWARM_IDLE,LIE_QSWARM_MAIN,LIE_QSWARM_MTP,LIE_QSWARM_FINAL,LIE_QSWARM_WAITING,LIE_QSWARM_DONE,LIE_QSWARM_FAILED} lie_cuda_qwen_serial_warm_phase;
typedef struct {
    lie_cuda_qwen_serial_warm_phase phase;
    uint32_t rows,next_rows,parity,poll_required;
    uint64_t captures;
} lie_cuda_qwen_serial_warm_status;
/* Original Graphs.warm: both cur parities and rows1..rows, then MTP rows1..rows.
 * rows0 selects the cache max_rows; model startup uses depth+1. Restores cur
 * before MTP; positions stay unchanged. It dirties numerical State as original:
 * original synthetic prompt warm/reset must follow before real requests.
 * No inference thread, queue or completion event is added. */
lie_status lie_cuda_qwen_serial_graph_warm_begin(lie_cuda_qwen_serial *,uint32_t rows,lie_error *);
lie_status lie_cuda_qwen_serial_graph_warm_step(lie_cuda_qwen_serial *,lie_error *);
lie_status lie_cuda_qwen_serial_graph_warm_snapshot(lie_cuda_qwen_serial *,lie_cuda_qwen_serial_warm_status *,lie_error *);
#ifdef __cplusplus
}
#endif
#endif
