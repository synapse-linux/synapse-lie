/* SPDX-License-Identifier: MIT */
#ifndef LIE_CUDA_QWEN4EXP_PLE_UPLOAD_H
#define LIE_CUDA_QWEN4EXP_PLE_UPLOAD_H
#include "lie/cuda_qwen4exp_ple.h"
#ifdef __cplusplus
extern "C" {
#endif

/* Queue the gathered BF16 PLE table rows from pinned host storage into the
 * model's device WORDS span. The source is borrowed until completion on stream;
 * no allocation, wait, stream, event or worker is created here. */
lie_status lie_cuda_qwen4exp_ple_words_upload_enqueue(
    lie_cuda_span host_rows,lie_cuda_span device_words,uint64_t bytes,
    void *stream,lie_error *);

#ifdef __cplusplus
}
#endif
#endif
